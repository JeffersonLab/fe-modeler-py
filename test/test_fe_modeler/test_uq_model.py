import os
from unittest import TestCase
import sys

import numpy as np

# This makes the tests work from command line and IDE
sys.path.append(os.path.realpath(f"{os.path.dirname(__file__)}/../../src/fe_modeler"))
import fe_modeler.model as md
model_dir = os.path.realpath(f"{os.path.dirname(__file__)}/../../models")

class TestUQModel(TestCase):

    def test_model_all_zeros(self):
        name = 'uq_model_all_cavities_all_detectors_231216'
        model = md.TriModelUQ(model_name=name, model_dir=model_dir)

        pred, uq = model.predict(np.zeros(200))

        exp_pred = np.array(
            [28.684, 21.709, 11.245, 5.355, 17.473, 0.221, 0.057, 6.871, 11.175, 20.196, 22.869, 22.222, 13.766, 1.036,
             0.5, 0.141, 0.176, -0.004, 0.004, 0.002, 0.159, 1.363, 1.216, 1.43, 0.308, 0.96])
        exp_uq = np.array(
            [5.604, 4.278, 16.089, 2.805, 37.405, 1.239, 0.351, 2.531, 5.751, 2.737, 0.987, 5.804, 2.98, 0.59, 0.186,
             0.223, 0.328, 2.215, 0.122, 0.566, 0.219, 0.904, 0.479, 0.407, 0.498, 0.81])

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")

    def test_model_all_ones(self):
        name = 'uq_model_all_cavities_all_detectors_231216'
        # model = md.TriModelUQ(model_name=name, model_dir='models')
        model = md.TriModelUQ(model_name=name, model_dir=model_dir)

        pred, uq = model.predict(np.ones(200))

        exp_pred = np.array([-17.926, -31.706, -28.329, -33.121, -23.066, 32.641, 1.364, -20.53, -33.012, -5.796,
                             -14.061, 73.911, 16.741, -11.031, -6.126, -2.266, -5.566, -6.075, -0.014, 0.145, -1.066,
                             -9.216, 1.717, -3.369, -0.286, 1.314])
        exp_uq = np.array(
            [22.52, 15.355, 9.709, 21.901, 26.794, 31.993, 3.146, 11.729, 31.958, 9.012, 16.988, 86.34, 17.643, 6.439,
             3.359, 1.489, 5.733, 6.42, 0.877, 4.376, 1.045, 13.798, 3.803, 4.124, 3.147, 5.61])

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")
