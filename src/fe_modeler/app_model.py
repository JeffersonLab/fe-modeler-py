from datetime import datetime
from threading import Lock
from typing import List, Dict, Optional, Any, Tuple

import numpy as np
from matplotlib.figure import Figure

from cavity import generate_cavities, Cavity
from detector import generate_detectors, Detector
import model
from optimizers import run_nsga2


class State:
    instance = None
    lock = Lock()

    class __State:
        """Private inner class that holds the singleton's state"""
        def __init__(self):
            # Application state
            self.model_name: str = 'my_model'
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
            self.cavity_config: Optional[Dict[str, Cavity]] = None
            self.modeled_cavities: Optional[List[str]] = None
            self.modeled_detectors: Optional[List[str]] = None

            self.candidate_solutions = None
            self.candidate_fitness = None
            self.candidate_outputs = None
            self.selected_solution_index = None

    def __init__(self):
        with self.lock:
            if State.instance is None:
                State.instance = State.__State()

    def set_query_parameters(self, linac: str, config_datetime: datetime, mya_deployment: str, gset_lbound: float,
                             gset_ubound: float):
        with self.lock:
            self.instance.linac = linac
            self.instance.config_datetime = config_datetime
            self.instance.gset_lbound = gset_lbound
            self.instance.gset_ubound = gset_ubound
            self.instance.mya_deployment = mya_deployment

    def initialize_fe_problem(self):
        with self.lock:
            self.instance.cavities = generate_cavities(date=self.instance.config_datetime,
                                                       linac_name=self.instance.linac,
                                                       lower=self.instance.gset_lbound, upper=self.instance.gset_ubound,
                                                       deployment=self.instance.mya_deployment)
            self.instance.detectors = generate_detectors(date=self.instance.config_datetime,
                                                         linac_name=self.instance.linac)

            try:
                self.instance.fe_problem = model.FEProblem(model_name=self.instance.model_name,
                                                           cavities=self.instance.cavities)
                self.instance.fe_problem_status = "Ready"
                self.instance.fe_problem_ready = True
            except Exception as ex:
                self.instance.fe_problem_status = "Error loading"
                raise ex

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

        return {'solution_set': solution_set,
                'solution_outputs': self.instance.candidate_outputs,
                'fitness_set': self.instance.candidate_fitness,
                'input_names': self.instance.fe_problem.model.input_names,
                'output_names': self.instance.fe_problem.model.output_names,
                'input_init': self.instance.fe_problem.x_init_all,
                'output_init': self.instance.fe_problem.output_init,
                'fitness_init': self.instance.fe_problem.fitness_init,
                'objective_names': self.instance.fe_problem.obj_names,
                'xl': self.instance.fe_problem.xl,
                'xu': self.instance.fe_problem.xu}

    def run_nsga2(self):
        with self.lock:
            X, F = run_nsga2(self.instance.fe_problem)
            self.instance.candidate_solutions = X
            self.instance.candidate_fitness = F
            outputs = [self.instance.fe_problem.model.predict(self.instance.fe_problem.get_full_x(X[i, :])) for i in
                       range(X.shape[0])]
            self.instance.candidate_outputs = np.concatenate(outputs, axis=0)

    def get_characterization_plots(self) -> Tuple[Figure, Figure]:
        with self.lock:
            fig_n, fig_g = self.instance.fe_problem.model.characterization_plot(self.instance.fe_problem.x_init_all)
            return fig_n, fig_g

    def is_fe_problem_ready(self):
        with self.lock:
            return self.instance.fe_problem_ready

    def set_selected_solution(self, index: int):
        with self.lock:
            self.instance.selected_solution_index = index

    def get_selected_solution(self):
        with self.lock:
            return self.instance.selected_solution_index
