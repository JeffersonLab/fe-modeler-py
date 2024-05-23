import json
import os.path
from copy import deepcopy
from datetime import datetime
from threading import Lock
from typing import Dict, Optional, Any, Tuple

import numpy as np
from matplotlib.figure import Figure

from cavity import generate_cavities, Cavity, CavityEncoder, make_cavity_from_config
from detector import generate_detectors, Detector, DetectorEncoder, make_detector_from_config
import model
from optimizers import get_nsga2, run_nsga2_iterations, run_greedy, ScaledRepair


class State:
    instance = None
    lock = Lock()

    class __State:
        """Private inner class that holds the singleton's state"""

        def __init__(self):
            # Application state
            self.app_dir = os.path.realpath(os.path.dirname(__file__) + "/../..")
            self.config_dir = os.path.join(self.app_dir, "config")
            self.save_dir = os.path.join(self.app_dir, "saves")
            # self.model_name: str = 'my_model'
            # self.model_name: str = 'uq_model_all_cavities_all_detectors_231216'
            # self.model_name: str = 'sqr_run-03_21_24'
            # self.model_name: str = 'sqr_two_layer_run-03_31_24'
            # self.model_name: str = 'sqr_four_layer_run-04_01_24'
            # self.model_name: str = '050924-gradscan-only_cryorange1'
            # self.model_name: str = "032924_gradscan_demos_may9-14_cryorange1"
            self.model_name: str = "032924_gradscan_demos_may9-19_cryorange1"
            self.linac: Optional[str] = None
            self.mya_deployment: Optional[str] = None
            self.config_datetime: Optional[datetime] = None
            self.gset_lbound: Optional[float] = None
            self.gset_ubound: Optional[float] = None
            self.fe_problem_ready = False
            self.fe_problem_status: str = "Uninitialized"
            self.fe_problem: Optional[model.FEProblem] = None

            self.cavities: Optional[Dict[str, Cavity]] = None
            self.detectors: Optional[Dict[str, Detector]] = None

            self.candidate_solutions = None
            self.candidate_uq = None
            self.candidate_fitness = None
            self.candidate_outputs = None
            self.selected_solution_index = None

            # For caching the pymoo algorithm (e.g., NSGA2) so that user can run more iterations if not converged.
            self.algorithm = None

    def __init__(self):
        with self.lock:
            if State.instance is None:
                State.instance = State.__State()

    def get_config_dir(self):
        return self.instance.config_dir

    def get_save_dir(self):
        return self.instance.save_dir

    def set_query_parameters(self, linac: str, config_datetime: datetime, mya_deployment: str, gset_lbound: float,
                             gset_ubound: float):
        with self.lock:
            self.instance.linac = linac
            self.instance.config_datetime = config_datetime
            self.instance.gset_lbound = gset_lbound
            self.instance.gset_ubound = gset_ubound
            self.instance.mya_deployment = mya_deployment

    def output_config(self) -> str:
        """Return a string with information needed to construct an FEProblem, excluding the model"""
        cavities = json.dumps(self.instance.cavities, indent=2, cls=CavityEncoder)
        detectors = json.dumps(self.instance.detectors, indent=2, cls=DetectorEncoder)
        cfg = {'cavities': json.loads(cavities), "detectors": json.loads(detectors)}
        return json.dumps(cfg, indent=2)

    def _load_config(self, filename: str):
        """Load the information needed to construct an FEProblem, excluding the model"""
        with open(filename, "r") as f:
            cfg = json.loads(f.read())
            cavities = {}
            for name in cfg['cavities'].keys():
                cavities[name] = make_cavity_from_config(cfg['cavities'][name])
            detectors = {}
            for name in cfg['detectors'].keys():
                detectors[name] = make_detector_from_config(cfg['detectors'][name])

        self.instance.cavities = cavities
        self.instance.detectors = detectors

    def generate_historical_config(self):
        """Generate a problem configuration from historical data"""
        self.instance.cavities = generate_cavities(date=self.instance.config_datetime,
                                                   linac_name=self.instance.linac,
                                                   lower=self.instance.gset_lbound, upper=self.instance.gset_ubound,
                                                   deployment=self.instance.mya_deployment)
        self.instance.detectors = generate_detectors(date=self.instance.config_datetime,
                                                     linac_name=self.instance.linac)

    def clear_fe_problem(self):
        self.instance.fe_problem = None
        self.instance.fe_problem_status = "Uninitialized"
        self.instance.fe_problem_ready = False
        self.instance.selected_solution_index = None
        self.instance.algorithm = None
        self.instance.algorithm_name = None
        self.instance.candidate_outputs = None
        self.instance.candidate_fitness = None
        self.instance.candidate_solutions = None
        self.instance.candidate_uq = None

    def initialize_fe_problem(self, config_file: Optional[str] = None):
        with self.lock:
            try:
                if config_file is None:
                    self.generate_historical_config()
                else:
                    self._load_config(config_file)
                self.clear_fe_problem()
                self.instance.fe_problem = model.FEProblem(model_name=self.instance.model_name,
                                                           cavities=self.instance.cavities)
                self.instance.fe_problem_status = "Ready"
                self.instance.fe_problem_ready = True
            except Exception as ex:
                self.instance.fe_problem_status = "Error loading"
                raise ex

    def get_algorithm_iteration_count(self):
        """Get how many steps or generations the current optimizer has run."""
        with self.lock:
            if self.instance.algorithm is None:
                return 0

            # TODO: Look at making these counts the same.  Or make this better somehow.
            if isinstance(self.instance.algorithm, dict):
                return self.instance.algorithm['n_iter']
            else:
                return self.instance.algorithm.n_iter

    def get_candidate_solutions(self):
        with self.lock:
            return self.instance.candidate_solutions

    def get_candidate_fitness(self):
        with self.lock:
            return self.instance.candidate_fitness

    def get_solution_info(self) -> Dict[str, Any]:
        with self.lock:
            solution_set = []
            for i in range(self.instance.candidate_solutions.shape[0]):
                solution_set.append(self.instance.fe_problem.get_full_x(self.instance.candidate_solutions[i, :]))

        if len(solution_set) > 0:
            solution_set = np.concatenate(solution_set).reshape(-1, len(solution_set[0]))
        else:
            solution_set = None

        # xl, xu exclude the locked cavities.  Include the locked cavities here, with xl/xu the same as the locked gset
        xl = self.instance.fe_problem.get_full_x(self.instance.fe_problem.xl)
        xu = self.instance.fe_problem.get_full_x(self.instance.fe_problem.xu)

        return {'solution_set': solution_set,
                'solution_outputs': self.instance.candidate_outputs,
                'solution_uqs': self.instance.candidate_uq,
                'fitness_set': self.instance.candidate_fitness,
                'input_names': self.instance.fe_problem.model.input_names,
                'output_names': self.instance.fe_problem.model.output_names,
                'input_init': self.instance.fe_problem.x_init_all,
                'output_init': self.instance.fe_problem.output_init,
                'fitness_init': self.instance.fe_problem.fitness_init,
                'objective_names': self.instance.fe_problem.obj_names,
                'xl': xl,
                'xu': xu}

    def get_algorithm(self):
        """Get the current checkpoint/algorithm"""
        with self.lock:
            return self.instance.algorithm

    def run_optimizer(self, name, *args, **kw_args):
        """This runs the optimizer specified by name passing it args and kw_args."""

        # Check if we're switching algorithms.  If so, delete the existing algorithm
        if self.instance.algorithm_name is not None and self.instance.algorithm_name != name:
            self.instance.algorithm = None

        # Make sure we track the name we're using this time
        self.instance.algorithm_name = name

        if name == "greedy":
            self.__run_greedy(*args, **kw_args)
        elif name == "nsga2":
            self.__run_nsga2(*args, **kw_args)
        else:
            raise ValueError(f"Unsupported optimizer '{name}'")

    def __run_greedy(self, step_down: float = -0.5, step_up: float = 0.1, n_iters: int = 10) -> None:
        """Run the simple greed optimizer.  Make sure calling method invokes the lock to prevent multiple calls.

        Args:
            step_down: How large of step to try when stepping cavities down
            step_up: How large of a step to try when stepping cavities back up to recover energy
            n_iters: How many steps down to take
        """
        with self.lock:
            X, F, self.instance.algorithm = run_greedy(problem=self.instance.fe_problem, step_down=step_down,
                                                       step_up=step_up, num_steps=n_iters,
                                                       checkpoint=self.instance.algorithm)
            self.instance.candidate_solutions = X
            self.instance.candidate_fitness = F
            outputs = []
            uq = []
            for i in range(X.shape[0]):
                o, u = self.instance.fe_problem.model.predict(self.instance.fe_problem.get_full_x(X[i, :]))
                outputs.append(o)
                uq.append(u)
            self.instance.candidate_outputs = np.concatenate(outputs, axis=0)
            self.instance.candidate_uq = np.concatenate(uq, axis=0)

    @staticmethod
    def __generate_population_from_greedy(problem: "FEProblem", pop_size: int) -> np.ndarray:
        """Generate a population of solutions that is roughly of a requested size from the greedy optimizer."""
        num_steps = int(np.ceil(pop_size / 6))
        X, F, checkpoint = run_greedy(problem, step_down=-0.5, step_up=0.1, num_steps=num_steps)

        return ScaledRepair().scale(problem, X)

    def __run_nsga2(self, n_iters: int = 50) -> None:
        """Run the nsga2 optimizer.  Make sure calling method invokes the lock to prevent multiple calls.

        Args:
            n_iters: How many iterations to run the GA
        """
        if self.instance.algorithm is None:
            X = self.__generate_population_from_greedy(problem=self.instance.fe_problem, pop_size=1_000)
            self.instance.algorithm = get_nsga2(sampling=X)
            self.instance.algorithm.setup(self.instance.fe_problem, termination=('n_gen', 1_000_000))

        X, F, self.instance.algorithm = run_nsga2_iterations(self.instance.algorithm, n_iters=n_iters,
                                                             fe_problem=self.instance.fe_problem)
        self.instance.candidate_solutions = X
        self.instance.candidate_fitness = F
        outputs = []
        uq = []
        for i in range(X.shape[0]):
            o, u = self.instance.fe_problem.model.predict(self.instance.fe_problem.get_full_x(X[i, :]))
            outputs.append(o)
            uq.append(u)
        self.instance.candidate_outputs = np.concatenate(outputs, axis=0)
        self.instance.candidate_uq = np.concatenate(uq, axis=0)

    def get_characterization_plots(self) -> Tuple[Figure, Figure]:
        with self.lock:
            fig_n, fig_g = self.instance.fe_problem.model.characterization_plot(self.instance.fe_problem.x_init_all)
            return fig_n, fig_g

    def is_fe_problem_ready(self):
        with self.lock:
            return self.instance.fe_problem_ready

    def get_cavities(self):
        with self.lock:
            # Return a deep copy so that we don't accidentally change it or end up with other race condition
            return deepcopy(self.instance.fe_problem.all_cavities)

    def set_selected_solution(self, index: int):
        with self.lock:
            self.instance.selected_solution_index = index

    def get_selected_solution(self):
        with self.lock:
            return self.instance.selected_solution_index
