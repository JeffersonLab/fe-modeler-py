import argparse
import sys
import threading
import time
from datetime import datetime
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
import seaborn as sns
from PySide6.QtWidgets import QApplication

from matplotlib import pyplot as plt
from pandas.plotting import parallel_coordinates
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

import app_model
from model import FEProblem
from gui import MainWindow
from optimizers import run_nsga2
import util


#
# class FEProblem(ElementwiseProblem):
#
#     def __init__(self, x_init: np.ndarray, xl: np.ndarray, xu: np.ndarray, locked_index: Optional[np.ndarray] = None,
#                  locked_values: Optional[np.ndarray] = None, n_var: int = 32, n_obj: int = 3, n_ieq_constr: int = 2):
#         super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=n_ieq_constr, xl=xl, xu=xu)
#         self.model = FEModel(model_name='model.onnx', model_dir=util.MODEL_DIR)
#
#         if locked_index is not None and locked_values is None:
#             raise ValueError("locked_index and locked_values must both be None or not None together")
#         elif locked_index is None and locked_values is not None:
#             raise ValueError("locked_index and locked_values must both be None or not None together")
#
#         # Tracked the gradients that are locked
#         self.locked_values = None
#         self.locked_index = None
#         self.has_locked = False
#         if locked_index is not None:
#             self.has_locked = True
#             self.locked_index = locked_index.copy()
#         if locked_values is not None:
#             self.locked_values = locked_values.copy()
#
#         # Save the initial input
#         self.x_init = self._included_locked(x_init)
#
#     def _included_locked(self, x: np.ndarray) -> np.ndarray:
#         """Make a copy that includes the locked values inserted as needed"""
#         if self.has_locked:
#             x_copy = x.copy()
#             np.insert(x_copy, self.locked_index, self.locked_values)
#             return x_copy
#         else:
#             return x
#
#     def _evaluate(self, x, out, *args, **kwargs):
#         x_all = self._included_locked(x)
#         rad = self.model.predict(x_all)
#         n_rad = rad[0, 0:6]
#         g_rad = rad[0, 6:12]
#
#         gradient_delta = np.sum(x_all - self.x_init)
#         # Objectives
#         f0 = np.sum(n_rad)  # Total neutron dose
#         f1 = np.sum(g_rad)  # Total gamma dose
#         f2 = -gradient_delta  # Total gradient change, negative so we minimize the loss of gradient
#
#         c0 = -2 - gradient_delta  # <=0  Don't drop total energy gain by more than 2 MV/m.
#         c1 = gradient_delta - 1  # <=0  Don't raise total energy gain by more than 1 MV/m.
#
#         out['G'] = [c0, c1]
#         out['F'] = [f0, f1, f2]
#         # out['F'] = [f0, f1]

#
# def process_cavities(cavities: Dict[str, Cavity], modeled_cavities: List[str]) -> Dict[str, Any]:
#     """Take a set of cavities and returns what is needed for optimization.
#
#     Args:
#         cavities: A dictionary of CED names to the matching Cavity object for cavities that could be included in
#         modeled_cavities: A list of cavity names that are used by the model
#
#     Returns:
#         A dictionary with the following structure:
#         {
#           opt_cavities: Dictionary of the cavities being used (Dict[Cavity]),
#           gset_init: initial gradients (np.ndarray),
#           locked_index: locked gset indices (None or np.ndarray),
#           locked_values: locked gset values (None or np.ndarray),
#           lbounds: optimization input lower bounds (np.ndarray),
#           ubounds: optimization input upper bounds (np.ndarray)
#         }
#     """
#
#     # Construct the data structures needed for the optimization
#     optimization_set = {}
#     # This may throw if the modeled cavity is not in the CED.  Weird, but should catch in the main process and report an
#     # error.
#     for cav in modeled_cavities:
#         optimization_set[cav] = cavities[cav]
#
#     i = 0
#     locked_indices = []
#     locked_values = []
#     gset_init = []
#     lbounds = []
#     ubounds = []
#     for name in sorted(optimization_set.keys()):
#
#         # Track which cavities are locked
#         if optimization_set[name].locked:
#             locked_indices.append(i)
#             locked_values.append(optimization_set[name].gset)
#         else:
#             gset_init.append(optimization_set[name].gset)
#             lbounds.append(optimization_set[name].lower)
#             ubounds.append(optimization_set[name].upper)
#         i += 1
#
#     out = {'opt_cavities': optimization_set, 'gset_init': np.array(gset_init)}
#     if len(locked_indices) > 0:
#         out['locked_index'] = np.array(locked_indices)
#         out['locked_values'] = np.array(locked_values)
#     else:
#         out['locked_index'] = None
#         out['locked_values'] = None
#
#     out['lbounds'] = np.array(lbounds)
#     out['ubounds'] = np.array(ubounds)
#
#     return out


def demo_main():
    x_init = util.get_initial_gsets()
    (xl, xu) = util.get_gset_bounds(x_init=x_init)

    problem = FEProblem(x_init=x_init, xl=xl, xu=xu)
    rad_init = problem.model.predict(x_init)
    input_labels = util.get_input_labels()
    objective_labels = util.get_objective_labels()

    algorithm = NSGA2(
        pop_size=100,
        n_offsprings=100,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True
    )
    termination = get_termination("n_gen", 400)
    res = minimize(problem,
                   algorithm,
                   termination,
                   seed=1,
                   save_history=True,
                   # save_history=False,
                   verbose=True)
    # verbose=False)

    X = res.X
    F = res.F

    plot_results_inputs(problem=problem, X=X, x_init=x_init, input_labels=input_labels)

    n_init = np.sum(rad_init[0, 0:6])
    g_init = np.sum(rad_init[0, 6:12])
    print(f"Initial Total Gradient: {x_init}")
    print(f"Neutron: {n_init}")
    print(f"Gamma: {g_init}")

    plot_results_outputs(F=F, f_init=(n_init, g_init, 0), objective_labels=objective_labels)


def plot_results_inputs(problem, X, x_init, input_labels):
    xl, xu = problem.bounds()
    n_ga = X.shape[0]
    df = pd.DataFrame(np.append(X, x_init.reshape(1, -1), axis=0), columns=input_labels)
    df['kind'] = ['GA'] * n_ga + ['orig']
    df_melt = df.melt(id_vars=['kind'])
    plt.figure(figsize=(7, 5))
    sns.scatterplot(x='variable', y='value', data=df_melt, alpha=0.5, hue='kind')
    plt.xticks(rotation=90)
    plt.grid(True)
    plt.ylim(np.min(xl), np.max(xu))
    plt.title("Design Space")
    plt.show()

    # Plot
    df = pd.DataFrame(X - x_init.reshape(1, -1), columns=input_labels)
    df = df.reset_index(drop=False)
    plt.figure(figsize=(12, 6))
    parallel_coordinates(df, 'index')
    plt.grid(True)
    plt.gca().get_legend().remove()
    plt.gca().hlines(0, xmin=0, xmax=31, color='k')
    plt.xticks(rotation=90)
    plt.title("Cavity Gradient Change")
    plt.show()


def plot_results_outputs(F, f_init, objective_labels):
    num_objs = F.shape[1]
    fig, axs = plt.subplots(nrows=num_objs, ncols=num_objs, figsize=(10, 10))
    for i in range(num_objs):
        for j in range(num_objs):
            ax = axs[j, i]
            if j > i:
                continue
            if i == j:
                ax.hist(F[:, i])
                ax.vlines(f_init[i], color='y', ymin=0, ymax=2)
                ax.set_title(f"Distribution of F{i}: {objective_labels[i]}")
            else:
                xlim = get_padded_range(F[:, i], f_init[i])
                ylim = get_padded_range(F[:, j], f_init[j])

                df = pd.DataFrame(F)
                ax.scatter(df.iloc[:, i], df.iloc[:, j], label="GA", marker='.', color='b')
                ax.scatter(f_init[i], f_init[j], label="orig", marker="*", color="r")
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
                ax.set_title(f"Objective Space\n({objective_labels[i]} x {objective_labels[j]})")
                ax.set_xlabel(f"F{i}: {objective_labels[i]}")
                ax.set_ylabel(f"F{j}: {objective_labels[j]}")
                ax.legend()

    plt.tight_layout()
    plt.show()


def get_padded_range(F: np.ndarray, f_init: float, pad: float = 0.1) -> List[float]:
    """Take a numpy array and a float, figure out the range of that data, then pad it."""
    lim = [min(float(np.min(F)), f_init), max(float(np.max(F)), f_init)]
    frange = lim[1] - lim[0]
    lim[0] = lim[0] - pad * frange
    lim[1] = lim[1] + pad * frange
    return lim


# def get_cavity_config(date: datetime, linac_name: str, lower: float, upper: float, deployment: str, modeled_detectors):
#     # Query historical data to generate a set of cavities that will be used
#     cavities = generate_cavities(date=date, linac_name=linac_name, lower=lower, upper=upper, deployment=deployment)
#     detectors = generate_detectors(date=date, linac_name=linac_name)
#
#     # Figure out which cavities are being modeled.  Un-modeled cavities need to be excluded from the optimization
#     # problem.
#     modeled_cavities = []
#     for zone in ["1L22", '1L23', '1L24', '1L25']:
#         for cav in range(1, 9):
#             modeled_cavities.append(f"{zone}-{cav}")
#
#     return process_cavities(cavities=cavities, modeled_cavities=modeled_cavities)


def main():
    fmt = '%Y-%m-%d %H:%M:%S.%f'
    parser = argparse.ArgumentParser(prog="fe_modeler", description="Run an optimization on a given machine state")
    parser.add_argument('-t', '--timestamp', type=str, required=False,
                        help=f"Timestamp of the initial CEBAF configuration ('{fmt}')")
    parser.add_argument('-c', '--cfg', type=str, required=False,
                        help="The config file to use for initial machine configuration")
    parser.add_argument('-l', '--lower', type=float, required=False, default=3.0,
                        help="Lower bound relative to cavity's initial GSET. (GSET - lower = bound, default=3.0")
    parser.add_argument('-u', '--upper', type=float, required=False, default=0.5,
                        help="Lower bound relative to cavity's initial GSET. (GSET + upper = bound, default=0.5")
    parser.add_argument('-L', '--linac', type=str, required=True, choices=["NL", 'SL'],
                        help="The linac to model")
    parser.add_argument("-m", "--mya-deployment", type=str, required=False, default="ops",
                        help="MYA deployment to query for timestamped linac configuration")

    args = parser.parse_args()

    timestamp = datetime.now()
    if args.timestamp is not None:
        timestamp = datetime.strptime(args.timestamp, fmt)

    modeled_detectors = ['INX1L22', 'INX1L23', 'INX1L24', 'INX1L25', 'INX1L26', 'INX1L27']
    app_model.initialize_application(date=timestamp, linac_name=args.linac, lower=args.lower, upper=args.upper,
                                     deployment=args.mya_deployment, modeled_detectors=modeled_detectors)

    # cavity_config = get_cavity_config(date=timestamp, linac_name=args.linac, lower=args.lower, upper=args.upper,
    #                                   deployment=args.mya_deployment, modeled_detectors=modeled_detectors)

    # # Query historical data to generate a set of cavities that will be used
    # cavities = generate_cavities(date=timestamp, linac_name=args.linac, lower=args.lower, upper=args.upper,
    #                              deployment=args.mya_deployment)
    # detectors = generate_detectors(date=timestamp, linac_name=args.linac)
    #
    # # Figure out which cavities are being modeled.  Un-modeled cavities need to be excluded from the optimization
    # # problem.
    # modeled_cavities = []
    # for zone in ["1L22", '1L23', '1L24', '1L25']:
    #     for cav in range(1, 9):
    #         modeled_cavities.append(f"{zone}-{cav}")
    #
    # cavity_config = process_cavities(cavities=cavities, modeled_cavities=modeled_cavities)
    # problem = FEProblem(cavity_config=cavity_config)

    print(f"Running on {len(app_model.cavity_config['opt_cavities'])} cavities and {len(detectors)} detectors")

    # X, F = run_nsga2(problem, n_gen=1000, n_offsprings=200, verbose=True)
    X, F = run_nsga2(app_model.fe_problem, n_gen=1000, n_offsprings=200, verbose=True)

    # Plot results
    out = {}
    problem._evaluate(problem.x_init, out=out)
    neutron_init = out["F"][0]
    gamma_init = out["F"][1]
    # gamma_init = np.array([detectors[det].gamma_init for det in modeled_detectors])
    # neutron_init = np.array([detectors[det].neutron_init for det in modeled_detectors])
    plot_results_inputs(problem=problem, X=X, x_init=problem.get_full_x(), input_labels=sorted(modeled_cavities))
    plot_results_outputs(F, f_init=(np.sum(neutron_init), np.sum(gamma_init), 0),
                         objective_labels=["Total N", "Total G", "Gradient Loss"])
    print(X)
    print(F)


def wait_to_initialize(window: MainWindow, delay: float):
    """Pause a moment, then initialize the FEProblem through the MainWindow.

    Makes sure the window and event loop are ready before running any of its code.  Hopefully I find a better way to do
    this.

    Args:
        window: The MainWindow of the application
        delay: How long to pause
    """

    time.sleep(delay)
    window.setEnabled(True)
    window.input_widget.apply_button.clicked.emit()


def main_gui():
    App = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    t = threading.Thread(target=wait_to_initialize, args=(window, 1))
    t.start()
    sys.exit(App.exec())


if __name__ == '__main__':
    main_gui()
