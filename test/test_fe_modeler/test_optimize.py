from unittest import TestCase
import sys

import pandas as pd

sys.path.append(r"C:\Users\adamc\Dropbox\jlab\ai-field-emission\software-development\fe-modeler-py\src\fe_modeler")

from fe_modeler.app_model import State


class TestOptimizers(TestCase):

    def test_run_greedy(self):
        State().initialize_fe_problem(r"C:\Users\adamc\Dropbox\jlab\ai-field-emission\software-development\fe-modeler"
                                      r"-py\config\good-cebaf_config_nl_2023-12-18_2200ish.txt")

        num_steps = 10

        State().run_greedy(step_down=-0.5, step_up=0.1, num_steps=num_steps)
        info = State().get_solution_info()
        X = info['solution_set']
        F = info['fitness_set']
        checkpoint = State().get_algorithm()

        print(f"After {num_steps} steps")
        print(f"X:\n{X}")
        print(f"F:\n{F}")
        print(f"checkpoint:\n{checkpoint}")

        print("\n\n\n\n")
        print("========================")
        print("BEST")
        print("========================")
        print("X", X[len(X) - 1])
        print("F", F[len(F) - 1])

        print("\n\n\n\n")
        print("\n\n\n\n")
        #
        # State().run_greedy(step_down=-0.25, step_up=0.1, num_steps=num_steps)
        # info = State().get_solution_info()
        # X = info['solution_set']
        # F = info['fitness_set']
        # checkpoint = State().get_algorithm()
        #
        # print(f"After {num_steps} more steps")
        # print(f"X:\n{X}")
        # print(f"F:\n{F}")
        # print(f"checkpoint:\n{checkpoint}")
        #
        # print("\n\n\n\n")
        # print("========================")
        # print("BEST")
        # print("========================")
        # print("X", X[len(X)-1])
        # print("F", F[len(F)-1])
        #
