# from unittest import TestCase
# import os
# import sys
# # This makes the tests work from command line and IDE
# sys.path.append(os.path.realpath(f"{os.path.dirname(__file__)}/../../src/fe_modeler"))
#
# from fe_modeler.app_model import State
#
#
# config_dir = os.path.realpath(f"{os.path.dirname(__file__)}/../../config")
#
#
# class TestOptimizers(TestCase):
#
#     # TODO: Update this to run it directly from optimizer module and extend to cover nsga2
#     def test_run_greedy(self):
#         # Simple test that makes sure it can run at all.
#         State().initialize_fe_problem(f"{config_dir}/good-cebaf_config_nl_2023-12-18_2200ish.txt")
#
#         num_steps = 10
#
#         State().run_optimizer(name="greedy", step_down=-0.5, step_up=0.1, num_steps=num_steps)
#         info = State().get_solution_info()
#         X = info['solution_set']
#         F = info['fitness_set']
#         checkpoint = State().get_algorithm()
#
#         print(f"After {num_steps} steps")
#         print(f"X:\n{X}")
#         print(f"F:\n{F}")
#         print(f"checkpoint:\n{checkpoint}")
#
#         print("\n\n\n\n")
#         print("========================")
#         print("BEST")
#         print("========================")
#         print("X", X[len(X) - 1])
#         print("F", F[len(F) - 1])
#
#         print("\n\n\n\n")
#         print("\n\n\n\n")
#         #
#         # State().run_greedy(step_down=-0.25, step_up=0.1, num_steps=num_steps)
#         # info = State().get_solution_info()
#         # X = info['solution_set']
#         # F = info['fitness_set']
#         # checkpoint = State().get_algorithm()
#         #
#         # print(f"After {num_steps} more steps")
#         # print(f"X:\n{X}")
#         # print(f"F:\n{F}")
#         # print(f"checkpoint:\n{checkpoint}")
#         #
#         # print("\n\n\n\n")
#         # print("========================")
#         # print("BEST")
#         # print("========================")
#         # print("X", X[len(X)-1])
#         # print("F", F[len(F)-1])
#         #
