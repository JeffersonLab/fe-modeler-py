import math
from typing import Optional, List, Any, Dict, Tuple

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import onnxruntime as rt
from matplotlib.figure import Figure
from pymoo.core.problem import ElementwiseProblem

import util
from cavity import Cavity
import app_model

matplotlib.use("Qt5Agg")


class FEModel:
    def __init__(self, model_name: str, model_dir: str):
        self.model_name = None
        self.model_file = None
        self.model_dir = None
        self.session = None
        self.input_names = None
        self.output_names = None
        self.description = None
        self.load_model(model_name, model_dir)

    def load_model(self, model_name: str, model_dir: str) -> None:
        self.model_dir = f"{model_dir}/{model_name}"
        self.model_name = model_name
        self.model_file = f"{self.model_dir}/model.onnx"

        # Read in descriptive info about model
        with open(f"{self.model_dir}/input_names.txt") as f:
            self.input_names = [name.strip() for name in f.readlines()]
            app_model.modeled_cavities = self.input_names
        with open(f"{self.model_dir}/output_names.txt") as f:
            self.output_names = [name.strip() for name in f.readlines()]
            app_model.modeled_detectors = self.output_names
        with open(f"{self.model_dir}/README.txt") as f:
            self.description = "".join(f.readlines())

        # Load up the ONNX model file for use by application
        self.session = rt.InferenceSession(self.model_file)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError("Must first load model")

        inputs = {self.session.get_inputs()[0].name: [x.astype(np.float32)]}
        result = self.session.run(None, inputs)[0]
        return result

    def characterization_plot(self, gsets_init: np.ndarray) -> Tuple[Figure, Figure]:
        """Generate a matrix of plots where each plot is for the response to a single cavity.

        Args:
            gsets_init: The initial gradients from which each cavity will deviate from

        Returns:
            A tuple of matplotlib Figures, (neutron_plot, gamma_plot).
        """
        gradient_labels = self.input_names
        radiation_labels = self.output_names
        n_idx = []
        n_labels = []
        g_idx = []
        g_labels = []
        for idx, label in enumerate(radiation_labels):
            if "_nDsRt" in label:
                n_labels.append(label)
                n_idx.append(idx)

            if "_gDsRt" in label:
                g_labels.append(label)
                g_idx.append(idx)

        # noinspection PyTypeChecker
        fig_n, axs_n = plt.subplots(nrows=math.ceil(len(gsets_init)/8), ncols=8, figsize=(30, 20), sharey=True)
        fig_g, axs_g = plt.subplots(nrows=math.ceil(len(gsets_init)/8), ncols=8, figsize=(30, 20), sharey=True)

        # Scan from one up to three down, the zeros are to make the starting point clear.
        # steps = np.concatenate([np.zeros(10), np.linspace(0, 1, 101), np.linspace(1, -4, 501), np.zeros(10)])
        steps = np.linspace(1, -4, 101)

        for i in range(len(gsets_init)):
            gradients = []
            n_rates = []
            g_rates = []
            # i = 1
            gsets = gsets_init.copy()
            for step in steps:
                gsets[i] = gsets_init[i] + step

                out = self.predict(gsets)
                gradients.append(gsets.copy())
                n_rates.append(out[0, n_idx])
                g_rates.append(out[0, g_idx])

            gradient_df = pd.DataFrame(gradients, columns=gradient_labels)
            n_df = pd.DataFrame(n_rates, columns=n_labels)
            n_df.columns = n_df.columns.str[3:7]
            g_df = pd.DataFrame(g_rates, columns=g_labels)
            g_df.columns = g_df.columns.str[3:7]

            x = gradient_df.iloc[:, i]

            ax = axs_n[int(i / 8), i % 8]
            for col in n_df.columns:
                if i == len(gsets) - 1:
                    ax.plot(x, n_df[col], label=col)
                else:
                    ax.plot(x, n_df[col])
            ax.set_title(gradient_df.columns[i])
            ax.grid(True)

            ax = axs_g[int(i / 8), i % 8]
            for col in g_df.columns:
                if i == len(gsets) - 1:
                    ax.plot(x, g_df[col], label=col)
                else:
                    ax.plot(x, g_df[col])
            ax.set_title(gradient_df.columns[i])
            ax.grid(True)

        fig_n.subplots_adjust(0.05, 0.05, 0.85, 0.9, 0.2, 0.4)
        fig_n.legend(loc='outside right', bbox_to_anchor=(0.95, 0.5))
        fig_g.subplots_adjust(0.05, 0.05, 0.85, 0.9, 0.2, 0.4)
        fig_g.legend(loc='outside right', bbox_to_anchor=(0.95, 0.5))
        fig_n.suptitle("Model Neutron Response to Changing Individual Cavities")
        fig_g.suptitle("Model Gamma Response to Changing Individual Cavities")

        return fig_n, fig_g

    def __getstate__(self):
        """Override as the rt.InferenceSession does not pickle.  Optimize's save_history uses pickle on everything."""
        state = self.__dict__.copy()
        del state['session']
        return state

    def __setstate__(self, state):
        """Override as the rt.InferenceSession does not pickle.  Optimize's save_history uses pickle on everything."""
        self.__dict__.update(state)
        self.load_model(self.model_name, self.model_dir)


class FEProblem(ElementwiseProblem):
    def __init__(self, model_name: str, cavities: Dict[str, Cavity],
                 obj_names: Tuple[str] = ('Total N. (rem/h)', 'Total G. (rem/h)', 'Gradient Loss (MV/m)',
                                          'Avg. Neutron IQR', 'Avg. Gamma IQR'),
                 n_obj: int = 5, n_ieq_constr: int = 2,
                 max_gradient_gain: float = 0.5, max_gradient_loss: float = 0.5):

        if len(obj_names) != n_obj:
            raise ValueError("Number of objectives does not match number of objective names")

        self.model = FEModel(model_name=model_name, model_dir=util.MODEL_DIR)
        self.cavity_config = self.process_cavities(cavities, self.model.input_names)
        self.optimization_set = self.cavity_config['opt_cavities']
        self.x_init = self.cavity_config['gset_init']
        self.max_gradient_gain = max_gradient_gain
        self.max_gradient_loss = max_gradient_loss
        self.obj_names = obj_names
        locked_values = self.cavity_config['locked_values']
        locked_index = self.cavity_config['locked_index']
        xl = self.cavity_config['lbounds']
        xu = self.cavity_config['ubounds']
        n_var = len(self.x_init)

        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=n_ieq_constr, xl=xl, xu=xu)

        if locked_index is not None and locked_values is None:
            raise ValueError("locked_index and locked_values must both be None or not None together")
        elif locked_index is None and locked_values is not None:
            raise ValueError("locked_index and locked_values must both be None or not None together")
        elif locked_index is not None:
            if len(locked_index) != len(locked_values):
                raise ValueError("locked_index and locked_values must be the same length")

        # Tracked the gradients that are locked
        self.locked_values = None
        self.locked_index = None
        self.has_locked = False
        if locked_index is not None:
            self.has_locked = True
            self.locked_index = []
            last_write = None
            prev = None
            curr = None
            for i in range(len(locked_index)):

                prev = curr
                curr = locked_index[i]

                if prev is None:
                    # First index always gets added as is
                    self.locked_index.append(curr)
                    last_write = curr
                elif curr == prev + 1:
                    # If we have a run of locked indices, write the first index of the run
                    self.locked_index.append(last_write)
                else:
                    # This is the potential start of a new run.  Add the index and track the index if it is a run.
                    # The locked_index is index where the locked gset should appear when modification is done.  However,
                    # np.insert() takes the index value to mean where it should be inserted prior to modification.  Need
                    # to adjust the locked_index based on how many have been inserted prior to current value
                    last_write = curr - len(self.locked_index)
                    self.locked_index.append(last_write)

            self.locked_values = locked_values.copy()

        # Save the initial input
        self.x_init_all = self._included_locked(self.x_init)

        # Calculate the initial expected radiation after the problem has been initialized
        out = {}
        self._evaluate(self.x_init, out=out)
        self.fitness_init = out['F']
        self.output_init = self.model.predict(self.x_init_all)[0]

    def _included_locked(self, x: np.ndarray) -> np.ndarray:
        """Make a copy that includes the locked values inserted as needed"""
        if self.has_locked:
            x_copy = np.insert(x, self.locked_index, self.locked_values)
            return x_copy
        else:
            return x

    def get_full_x(self, x: Optional[np.ndarray] = None):
        if x is None:
            return self._included_locked(self.x_init)
        else:
            return self._included_locked(x)

    def _evaluate(self, x, out, *args, **kwargs):
        x_all = self._included_locked(x)
        rad = self.model.predict(x_all)
        n_rad = rad[0, 0:6]
        g_rad = rad[0, 6:12]

        gradient_delta = np.sum(x_all - self.x_init_all)
        # Objectives
        f0 = np.sum(n_rad)  # Total neutron dose
        f1 = np.sum(g_rad)  # Total gamma dose
        f2 = -gradient_delta  # Total gradient change, negative so we minimize the loss of gradient
        # Neutron IQR.  Assume the uncertainty is bigger for better solutions until model can tell me UQ
        f3 = 1 / (0.001 + np.sqrt(np.fabs(f0)))
        # Gamma IQR.  Assume the uncertainty is bigger for better solutions until model can tell me UQ
        f4 = 1 / (0.001 + np.sqrt(np.fabs(f1)))

        c0 = -self.max_gradient_loss - gradient_delta  # <=0  Don't drop total energy gain by more than max loss
        c1 = gradient_delta - self.max_gradient_gain  # <=0  Don't raise total energy gain by more than max gain.

        out['G'] = [c0, c1]
        out['F'] = [f0, f1, f2, f3, f4]

    def process_cavities(self, cavities: Dict[str, Cavity], model_inputs: List[str]) -> Dict[str, Any]:
        """Take a set of cavities and returns what is needed for optimization.

        Args:
            cavities: A dictionary of CED names to the matching Cavity object for cavities that could be included in
            model_inputs: A list of cavity names that are used as inputs to the model

        Returns:
            A dictionary with the following structure:
            {
              opt_cavities: Dictionary of the cavities being used (Dict[Cavity]),
              gset_init: initial gradients (np.ndarray),
              locked_index: locked gset indices (None or np.ndarray),
              locked_values: locked gset values (None or np.ndarray),
              lbounds: optimization input lower bounds (np.ndarray),
              ubounds: optimization input upper bounds (np.ndarray)
            }
        """

        # Construct the data structures needed for the optimization
        optimization_set = {}
        # This may throw if the modeled cavity is not in the CED.  Weird, but should catch in the main process and
        # report an error.
        for cav in model_inputs:
            optimization_set[cav] = cavities[cav]

        i = 0
        locked_indices = []
        locked_values = []
        gset_init = []
        lbounds = []
        ubounds = []

        # Important that we keep the same order for everything as the model expects for inputs.
        for name in model_inputs:

            # Track which cavities are locked
            if optimization_set[name].locked:
                locked_indices.append(i)
                locked_values.append(optimization_set[name].gset)
            else:
                gset_init.append(optimization_set[name].gset)
                lbounds.append(optimization_set[name].lower)
                ubounds.append(optimization_set[name].upper)
            i += 1

        out = {'opt_cavities': optimization_set, 'gset_init': np.array(gset_init)}
        if len(locked_indices) > 0:
            out['locked_index'] = np.array(locked_indices)
            out['locked_values'] = np.array(locked_values)
        else:
            out['locked_index'] = None
            out['locked_values'] = None

        out['lbounds'] = np.array(lbounds)
        out['ubounds'] = np.array(ubounds)

        return out
