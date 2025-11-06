import math
from copy import copy
from typing import Optional, List, Any, Dict, Tuple
import os
import json
import yaml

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
from model_utils import MinMaxScalerV2

matplotlib.use("QtAgg")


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
        self.model_dir = copy(f"{model_dir}/{model_name}")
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

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.session is None:
            raise RuntimeError("Must first load model")

        inputs = {self.session.get_inputs()[0].name: [x.astype(np.float32)]}

        prediction = self.session.run(None, inputs)[0]
        # Don't let radiation predictions be negative
        prediction = np.where(prediction < 0, 0, prediction)

        # Fake some UQ output since this model doesn't do that.
        n_idx = [i for i in range(len(self.output_names)) if self.output_names[i].endswith("_nDsRt")]
        g_idx = [i for i in range(len(self.output_names)) if self.output_names[i].endswith("_gDsRt")]
        nuq = 1 / (0.001 + np.sqrt(np.fabs(prediction[0, n_idx])))
        guq = 1 / (0.001 + np.sqrt(np.fabs(prediction[0, g_idx])))

        nuq = nuq.reshape(-1)
        guq = guq.reshape(-1)
        return prediction, np.concatenate([nuq, guq]).reshape(1, -1)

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
            if label.endswith("_nDsRt"):
                n_labels.append(label)
                n_idx.append(idx)

            if label.endswith("_gDsRt"):
                g_labels.append(label)
                g_idx.append(idx)

        # noinspection PyTypeChecker
        fig_n, axs_n = plt.subplots(nrows=math.ceil(len(gsets_init)/16), ncols=16, figsize=(40, 60), sharey=True)
        fig_g, axs_g = plt.subplots(nrows=math.ceil(len(gsets_init)/16), ncols=16, figsize=(40, 60), sharey=True)

        # This defines the offsets from the cavities starting gradient that will be explored
        steps = np.linspace(1, -3, 7)
        for i in range(len(gsets_init)):
            gradients = []
            n_rates = []
            g_rates = []
            # i = 1
            gsets = gsets_init.copy()
            for step in steps:
                gsets[i] = gsets_init[i] + step

                out, uq = self.predict(gsets)
                gradients.append(gsets.copy())
                n_rates.append(out[0, n_idx])
                g_rates.append(out[0, g_idx])

            gradient_df = pd.DataFrame(gradients, columns=gradient_labels)
            n_df = pd.DataFrame(n_rates, columns=n_labels)
            n_df.columns = n_df.columns.str[3:7]
            g_df = pd.DataFrame(g_rates, columns=g_labels)
            g_df.columns = g_df.columns.str[3:7]

            x = gradient_df.iloc[:, i]

            ax = axs_n[int(i / 16), i % 16]
            for col in n_df.columns:
                if i == len(gsets) - 1:
                    ax.plot(x, n_df[col], label=col)
                else:
                    ax.plot(x, n_df[col])
            ax.set_title(gradient_df.columns[i])
            ax.grid(True)

            ax = axs_g[int(i / 16), i % 16]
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


class SQRModelV1(FEModel):
    """This model does simultaneous quantile regression which uses only a single model for each quantile.

    This class is based around the registry code from the AI_SRF_Operations_FE repo while trying to not use it directly.
    """
    def __init__(self, model_name: str, model_dir: str) -> None:
        self.x_scaler = MinMaxScalerV2()
        self.y_scaler = MinMaxScalerV2()
        self.quantiles = [0.159, 0.5, 0.841]

        super().__init__(model_name=model_name, model_dir=model_dir)
        # self.load_model(model_name, model_dir)

    def load_model(self, model_name: str, model_dir: str) -> None:
        self.model_name = model_name
        self.model_dir = f"{model_dir}/{model_name}"

        self.x_scaler.load(f"{self.model_dir}/x_scaler")
        self.y_scaler.load(f"{self.model_dir}/y_scaler")
        self.session = rt.InferenceSession(f"{self.model_dir}/onnx_model/model.onnx")

        dl_config_file = f"{self.model_dir}/data_loader/config.yaml"
        if os.path.exists(dl_config_file):
            with open(dl_config_file, "r") as f:
                dl_config = yaml.safe_load(f)

        self.input_names = [util.convert_epics_to_ced_name(name[0:4]) for name in dl_config["x_columns"]]
        self.output_names = dl_config["y_columns"]

    def predict(self, data):
        x_scaled = self.x_scaler.forward(data).astype(np.float32).reshape(-1, len(self.input_names))
        predictions = []
        for q in self.quantiles:
            input_dict = {
                self.session.get_inputs()[0].name: x_scaled,
                self.session.get_inputs()[1].name: q*np.ones(shape=(x_scaled.shape[0], 1), dtype=np.float32)
            }
            output_list = [self.session.get_outputs()[0].name]
            q_pred = self.session.run(output_list, input_dict)[0]
            predictions.append(
                self.y_scaler.reverse(q_pred)
            )

        pred = predictions[1]
        uq = (predictions[2] - predictions[0]) / 2

        return pred, uq


class SQRModelV2(SQRModelV1):
    def __init__(self, model_name: str, model_dir: str) -> None:
        super().__init__(model_name=model_name, model_dir=model_dir)

    def load_model(self, model_name: str, model_dir: str) -> None:
        self.model_name = model_name
        self.model_dir = os.path.join(model_dir, model_name)

        self.x_scaler.load(os.path.join(self.model_dir, "x_scaler"))
        self.y_scaler.load(os.path.join(self.model_dir, "y_scaler"))
        self.session = rt.InferenceSession(os.path.join(self.model_dir, "model", "model.onnx"))

        # These are initialized as None in base class constructor which calls load_model
        self.input_names = []
        self.output_names = []

        in_file = os.path.join(self.model_dir, "input_columns.csv")
        out_file = os.path.join(self.model_dir, "output_columns.csv")
        if os.path.exists(in_file):
            with open(in_file, "r") as f:
                for line in f.readlines():
                    self.input_names.append(line.strip())
        if os.path.exists(out_file):
            with open(out_file, "r") as f:
                for line in f.readlines():
                    self.output_names.append(line.strip())

    def predict(self, data):
        # x_scaled = self.x_scaler.forward(data).astype(np.float32).reshape(-1, len(self.input_names))
        x_scaled = self.x_scaler.forward(data).astype(np.float32).reshape(-1, len(self.input_names))
        predictions = []
        for q in self.quantiles:
            input_dict = {
                self.session.get_inputs()[0].name: x_scaled,
                self.session.get_inputs()[1].name: q*np.ones(shape=(x_scaled.shape[0], 1), dtype=np.float32)
            }
            output_list = [self.session.get_outputs()[0].name]
            q_pred = self.session.run(output_list, input_dict)[0]
            predictions.append(
                self.y_scaler.reverse(q_pred)
            )

        pred = predictions[1]
        uq = (predictions[2] - predictions[0]) / 2

        return pred, uq


class TriModelUQ(FEModel):
    """This is a model that uses three underlying models to provide a prediction array and two arrays representing UQ.

    The distance between the two UQ arrays is interpreted as a variance on the range of outputs for uncertainty
    quantification.
    """
    # This model was trained using input data that was MinMax Scaled on [0, MAX_GRADIENT].

    def __init__(self, model_name: str, model_dir: str, max_gradient: float = 25.0) -> None:

        self.max_gradient = max_gradient
        self.config = None
        self.scalers = None

        # self.model and self.session handled in the FEModel parent class
        self.qr1_file = None
        self.qr1_model = None
        self.qr1_session = None
        self.qr3_file = None
        self.qr3_model = None
        self.qr3_session = None

        super().__init__(model_name, model_dir)

    def load_model(self, model_name: str, model_dir: str) -> None:
        self.model_dir = f"{model_dir}/{model_name}"
        self.model_name = model_name
        self.model_file = f"{self.model_dir}/pred_model.onnx"
        self.qr1_file = f"{self.model_dir}/qr1_model.onnx"
        self.qr3_file = f"{self.model_dir}/qr3_model.onnx"

        # Read in descriptive info about model
        with open(f"{self.model_dir}/input_names.txt") as f:
            self.input_names = [name.strip() for name in f.readlines()]
            app_model.modeled_cavities = self.input_names
        with open(f"{self.model_dir}/output_names.txt") as f:
            self.output_names = [name.strip() for name in f.readlines()]
            app_model.modeled_detectors = self.output_names
        with open(f"{self.model_dir}/README.txt") as f:
            self.description = "".join(f.readlines())

        with open(os.path.join(self.model_dir, 'config.json'), "r") as config_file:
            self.config = json.load(config_file)

        self.scalers = self.config['scalers']

        # Load up the ONNX model files for use by application
        self.session = rt.InferenceSession(self.model_file)
        self.qr1_session = rt.InferenceSession(self.qr1_file)
        self.qr3_session = rt.InferenceSession(self.qr3_file)

    def predict(self, data: np.ndarray):
        data_dict = {'x': data, 'y': np.array(np.zeros(1))}
        data = self.scale_data(data_dict)['x'].reshape(1, -1)

        predictions = self.session.run([self.session.get_outputs()[0].name], {"XScaled": data})[0]

        first_quantiles = self.qr1_session.run([self.qr1_session.get_outputs()[0].name], {"XScaled": data})[0]
        third_quantiles = self.qr3_session.run([self.qr3_session.get_outputs()[0].name], {"XScaled": data})[0]

        predictions = self.inverse_scale_predictions(predictions)
        first_quantiles = self.inverse_scale_predictions(first_quantiles)
        third_quantiles = self.inverse_scale_predictions(third_quantiles)

        uq = np.abs(predictions - first_quantiles)
        uq += np.abs(third_quantiles - predictions)
        uq /= 2

        predictions = np.where(predictions < 0, 0, predictions)

        return predictions, uq

    def scale_data(self, data):
        x = data['x'] / self.max_gradient
        y = (data['y'] - self.scalers['y'][0]) / (self.scalers['y'][1] - self.scalers['y'][0])
        return {'x': x, 'y': y}

    def inverse_scale_predictions(self, predictions):
        y = predictions * (self.scalers['y'][1] - self.scalers['y'][0]) + self.scalers['y'][0]
        return y


class SQRModelPerDetector(FEModel):

    def __init__(self, model_name: str, model_dir: str) -> None:
        self.models = {}
        self.inputs_per_model = {}
        self.input_indices_per_model = {}
        self.outputs_per_model = {}
        self.output_indices_per_model = {}

        super().__init__(model_name=model_name, model_dir=model_dir)

    def load_model(self, model_name: str, model_dir: str):
        self.model_name = model_name
        self.model_dir = os.path.join(model_dir, model_name)
        self.output_names = []
        self.input_names = []

        # This type of model needs to accept possibly more inputs than its component models will use.
        with open(os.path.join(self.model_dir, 'input_names.txt'), 'r') as f:
            self.input_names = [name.strip() for name in f.readlines()]

        for mod_name in os.listdir(self.model_dir):
            if not mod_name.startswith("model_detector_"):
                continue
            self.models[mod_name] = SQRModelV2(model_name=mod_name, model_dir=self.model_dir)

            # Track the input/output names for each model
            self.output_names += self.models[mod_name].output_names
            self.outputs_per_model[mod_name] = self.models[mod_name].output_names
            self.inputs_per_model[mod_name] = self.models[mod_name].input_names

        # Make a sorted unique input list for easy displays
        self.input_names = sorted(list(set(self.input_names)))
        self.output_names = sorted(list(set(self.output_names)))

        # Check that we the model outputs includes all the component outputs.  Similar for the inputs.
        for mod_name in self.models:
            for output in self.models[mod_name].output_names:
                if output not in self.output_names:
                    raise ValueError(
                        f"{model_name}: component model {mod_name} has output '{output}' not listed in output_names.")
            for input_name in self.models[mod_name].input_names:
                if input_name not in self.input_names:
                    raise ValueError(
                        f"{model_name}: component model {mod_name} has input '{input_name}' not listed in input_names.")

        # Figure out the index mapping from the global model's inputs/outputs to each individual model
        for mod_name in self.models.keys():
            input_indices = [-1] * len(self.models[mod_name].input_names)
            output_indices = [-1] * len(self.models[mod_name].output_names)
            for idx, input_name in enumerate(self.inputs_per_model[mod_name]):
                input_indices[idx] = self.input_names.index(input_name)
            for idx, output_name in enumerate(self.outputs_per_model[mod_name]):
                output_indices[idx] = self.output_names.index(output_name)

            self.input_indices_per_model[mod_name] = input_indices
            self.output_indices_per_model[mod_name] = output_indices

        self.input_names = [util.convert_epics_to_ced_name(name[0:4]) for name in self.input_names]

    def predict(self, data):
        outputs = np.zeros(shape=(1, len(self.output_names))) - 10000
        uqs = np.zeros(shape=(1, len(self.output_names))) - 10000
        for mod_name in self.models.keys():
            input_indices = self.input_indices_per_model[mod_name]
            output_indices = self.output_indices_per_model[mod_name]
            input_data = data[input_indices]
            pred, uq = self.models[mod_name].predict(input_data)
            for idx in range(pred.shape[1]):
                outputs[0][output_indices[idx]] = pred[0][idx]
                uqs[0][output_indices[idx]] = uq[0][idx]

        return outputs, uqs


class FEProblem(ElementwiseProblem):
    def __init__(self, model_name: str, cavities: Dict[str, Cavity],
                 obj_names: Tuple[str] = ('Total N. (rem/h)', 'Total G. (rem/h)', 'Energy Loss (MeV)',
                                          'Avg. Neutron IQR', 'Avg. Gamma IQR', 'Arc Trip Rate (trip/h)'),
                 n_obj: int = 6, n_ieq_constr: int = 3,
                 # obj_names: Tuple[str] = ('Total N. (rem/h)', 'Total G. (rem/h)', 'Energy Loss (MeV)',
                 #                          'Arc Trip Rate (trip/h)'),
                 # n_obj: int = 4, n_ieq_constr: int = 3,
                 max_energy_gain: float = 0.5, max_energy_loss: float = 0.5):

        if len(obj_names) != n_obj:
            raise ValueError("Number of objectives does not match number of objective names")

        # It's helpful to keep all the cavities information around.  Not just the ones currently being optimized.
        self.all_cavities = cavities

        # self.model = FEModel(model_name=model_name, model_dir=util.MODEL_DIR)
        # self.model = TriModelUQ(model_name=model_name, model_dir=util.MODEL_DIR)
        # self.model = SQRModelV1(model_name=model_name, model_dir=util.MODEL_DIR)
        self.model = SQRModelPerDetector(model_name=model_name, model_dir=util.MODEL_DIR)
        self.cavity_config = self.process_cavities(cavities, self.model.input_names)
        self.optimization_set = self.cavity_config['opt_cavities']
        self.x_init = self.cavity_config['gset_init']
        self.max_energy_gain = max_energy_gain
        self.max_energy_loss = max_energy_loss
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

        # Trip rate calculation can be expensive.  Better to use optimized numpy arrays than a loop.
        self.cavity_trip_slopes = np.ones(shape=(200,)) * -np.inf
        self.cavity_trip_offsets = -np.ones(shape=(200,))
        for idx, cav in enumerate(self.cavity_config['all_input_names']):
            if self.all_cavities[cav].trip_slope is not None:
                self.cavity_trip_slopes[idx] = self.all_cavities[cav].trip_slope
            if self.all_cavities[cav].trip_offset is not None:
                self.cavity_trip_offsets[idx] = self.all_cavities[cav].trip_offset

        # Save the initial input
        self.x_init_all = self._included_locked(self.x_init)
        self.energy_init = self.calculate_energy(self.x_init_all, True)

        # Calculate the initial expected radiation after the problem has been initialized
        out = self.evaluate_solution(self.x_init)
        self.fitness_init = out['F']
        pred, uq = self.model.predict(self.x_init_all)
        self.output_init = pred[0]
        self.output_init_uq = uq[0]

    def calculate_energy(self, x: np.ndarray, all_x: bool = False, skip_locked: bool = False) -> float:
        """Calculate the energy for all the cavities included in the underlying model.

        Args:
            x: The cavity gradients
            all_x: True if all the modeled cavities are present, not just the unlocked ones, False otherwise.
            skip_locked: Whether to skip the cavities that are locked
        """

        if all_x:
            x_all = x
        else:
            x_all = self.get_full_x(x)

        if len(x_all) != len(self.cavity_config['all_input_names']):
            raise ValueError("Can't calculate energy unless same number of gradients and cavities")

        total_energy = 0.0
        for idx, name in enumerate(self.cavity_config['all_input_names']):
            if skip_locked and self.all_cavities[name].locked:
                continue
            total_energy += self.all_cavities[name].calculate_energy(float(x_all[idx]))

        return total_energy

    def calculate_trip_rate(self, x: np.ndarray, all_x: bool = False) -> float:
        """Calculate the trip rate per eight-hour shift for the linac"""

        if all_x:
            x_all = x
        else:
            x_all = self.get_full_x(x)

        n_gradients = len(x_all)
        n_cavs = len(self.cavity_config['all_input_names'])
        if n_gradients != n_cavs:
            raise ValueError(f"Trip rate calculation requires equal number gradients ({n_gradients}) and cavities"
                             f" ({n_cavs})")

        # This gives back the trip rate in trips per shift
        trip_rate = np.sum(np.exp(self.cavity_trip_slopes * (x_all - self.cavity_trip_offsets)))

        return trip_rate / 8.0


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

    def evaluate_solution(self, x: np.ndarray) -> Dict[str, List[float]]:
        """Public method to evaluate a solution along constraints and objectives.

        Args:
            x: An array containing the unlocked values of a solution.  Will be combined with the locked by this method.
        """

        out = {}
        self._evaluate(x, out)
        return out

    def _evaluate(self, x, out, *args, **kwargs):
        """Protected method to evaluate a solution along constraints and objectives required by pymoo interface.

        Args:
            x: An array containing the unlocked values of a solution.  Will be combined with the locked by this method.
            out: A dictionary used to track the results of the evaluation, typically managed by the pymoo interface.
        """

        x_all = self._included_locked(x)
        rad, uq = self.model.predict(x_all)

        names = self.model.output_names

        n_idx = [i for i in range(len(names)) if names[i].endswith("_nDsRt")]
        g_idx = [i for i in range(len(names)) if names[i].endswith("_gDsRt")]
        n_rad = rad[0, n_idx]
        g_rad = rad[0, g_idx]

        energy_delta = self.energy_init - self.calculate_energy(x_all, all_x=True)
        # Objectives
        f0 = np.sum(n_rad)  # Total neutron dose
        f1 = np.sum(g_rad)  # Total gamma dose
        f2 = -energy_delta  # Total energy gain change, negative to minimize the loss of energy gain
        f5 = self.calculate_trip_rate(x_all, all_x=True)

        if uq is None:
            # If the model does not supply UQ information, then set the UQ at zero
            f3 = 0
            f4 = 0
        else:
            # We have actual UQ.  Assume bigger means more uncertain
            f3 = np.mean(uq[0, n_idx])
            f4 = np.mean(uq[0, g_idx])

        c0 = -self.max_energy_loss - energy_delta  # <=0  Don't drop total energy gain by more than max loss
        c1 = energy_delta - self.max_energy_gain  # <=0  Don't raise total energy gain by more than max gain.
        c2 = f5 - 10.0

        out['G'] = [c0, c1, c2]
        out['F'] = [f0, f1, f2, f3, f4, f5]
        # out['G'] = [c0, c1, c2]
        # out['F'] = [f0, f1, f2, f5]

    @staticmethod
    def process_cavities(cavities: Dict[str, Cavity], model_inputs: List[str]) -> Dict[str, Any]:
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
        all_names = []
        optimized_input_names = []

        # Important that we keep the same order for everything as the model expects for inputs.
        for name in model_inputs:
            all_names.append(name)
            # Track which cavities are locked
            if optimization_set[name].locked:
                locked_indices.append(i)
                locked_values.append(optimization_set[name].gset)
            else:
                optimized_input_names.append(name)
                gset_init.append(optimization_set[name].gset)
                lbounds.append(optimization_set[name].lower)
                ubounds.append(optimization_set[name].upper)
            i += 1

        out = {'opt_cavities': optimization_set, 'gset_init': np.array(gset_init)}
        if len(locked_indices) > 0:
            # noinspection PyTypedDict
            out['locked_index'] = np.array(locked_indices)
            # noinspection PyTypedDict
            out['locked_values'] = np.array(locked_values)
        else:
            out['locked_index'] = None
            out['locked_values'] = None

        out['lbounds'] = np.array(lbounds)
        out['ubounds'] = np.array(ubounds)
        out['all_input_names'] = all_names
        out['optimized_input_names'] = optimized_input_names

        return out
