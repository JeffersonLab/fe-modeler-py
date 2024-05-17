import os
from unittest import TestCase
import sys

import numpy as np
import pandas as pd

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
            [[28.684, 21.709, 11.245, 5.355, 17.473, 0.221, 0.057, 6.871, 11.175, 20.196, 22.869, 22.222, 13.766, 1.036,
             0.5, 0.141, 0.176, -0.004, 0.004, 0.002, 0.159, 1.363, 1.216, 1.43, 0.308, 0.96]])
        exp_uq = np.array(
            [[5.604, 4.278, 16.089, 2.805, 37.405, 1.239, 0.351, 2.531, 5.751, 2.737, 0.987, 5.804, 2.98, 0.59, 0.186,
             0.223, 0.328, 2.215, 0.122, 0.566, 0.219, 0.904, 0.479, 0.407, 0.498, 0.81]])

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-2, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")

    def test_model_all_ones(self):
        name = 'uq_model_all_cavities_all_detectors_231216'
        # model = md.TriModelUQ(model_name=name, model_dir='models')
        model = md.TriModelUQ(model_name=name, model_dir=model_dir)

        pred, uq = model.predict(np.ones(200))

        exp_pred = np.array([-17.926, -31.706, -28.329, -33.121, -23.066, 32.641, 1.364, -20.53, -33.012, -5.796,
                             -14.061, 73.911, 16.741, -11.031, -6.126, -2.266, -5.566, -6.075, -0.014, 0.145, -1.066,
                             -9.216, 1.717, -3.369, -0.286, 1.314])
        exp_pred[np.where(exp_pred < 0)] = 0
        exp_uq = np.array(
            [22.52, 15.355, 9.709, 21.901, 26.794, 31.993, 3.146, 11.729, 31.958, 9.012, 16.988, 86.34, 17.643, 6.439,
             3.359, 1.489, 5.733, 6.42, 0.877, 4.376, 1.045, 13.798, 3.803, 4.124, 3.147, 5.61])
        exp_uq[np.where(exp_uq < 0)] = 0

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")


class TestSQRModelV1(TestCase):

    def test_model_all_zeros(self):
        name = "sqr_run-03_21_24"
        model = md.SQRModelV1(model_name=name, model_dir=model_dir)

        pred, uq = model.predict(np.zeros(shape=(1, 200)))

        exp_pred = np.array([[1.38626776e+01, 4.76694525e+00, 1.17018621e+01, 4.10978735e-02,
                              1.51358468e+01, 8.10874554e-01, -5.58524448e-01, 7.64430061e-01,
                              5.72845039e+00, 9.46154160e+00, 5.97152057e+00, 3.41469830e+00,
                              6.03858867e-01, 2.57151729e-01, 9.86414707e-02, 6.71043241e-02,
                              4.40415720e-02, 3.54556685e-01, -1.44277236e-02, -1.77236988e-02,
                              -9.13966158e-03, 5.51983308e-01, 3.53981991e-01, 3.97906319e-01,
                              1.15806155e-01, 9.16283603e-02]])
        exp_q1 = np.array([[1.37462799e+01, 4.66515538e+00, 1.00903633e+01, -4.83611698e-01,
                            1.40799023e+01, 5.59486845e-01, -5.43065079e-01, 7.46348060e-01,
                            5.55215537e+00, 9.35773010e+00, 6.21773920e+00, 2.85201609e+00,
                            5.09727431e-01, 2.51448041e-01, 8.41319335e-02, 6.41383227e-02,
                            5.44246333e-02, 3.03504462e-01, -1.41948237e-02, -1.82185013e-02,
                            -8.86305751e-03, 4.88967498e-01, 3.20592723e-01, 3.71420618e-01,
                            1.13580548e-01, 7.83451805e-02]])
        exp_q2 = np.array([[1.41715723e+01, 5.91765562e+00, 1.53710042e+01, 1.71207791e+00,
                            1.87147124e+01, 1.67352113e+00, -3.70341133e-01, 1.25677537e+00,
                            6.60644984e+00, 9.74674336e+00, 6.75527569e+00, 4.90176986e+00,
                            1.39319210e+00, 2.72961494e-01, 1.46411402e-01, 9.92055416e-02,
                            6.60968039e-02, 5.05488913e-01, -1.09729323e-02, -1.23754049e-02,
                            -1.05599495e-03, 6.82732332e-01, 4.59999182e-01, 5.08370320e-01,
                            1.40342181e-01, 1.40158166e-01]])

        exp_uq = (exp_q2 - exp_q1) / 2

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")

    def test_model_all_ones(self):
        name = "sqr_run-03_21_24"
        model = md.SQRModelV1(model_name=name, model_dir=model_dir)

        pred, uq = model.predict(np.ones(shape=(1, 200)))

        exp_pred = np.array([[1.88660363e+01, 9.53927944e+00, 2.27371815e+01, 4.76089298e+00,
                              2.44083070e+01, 1.83415048e+00, -2.41720729e-01, 3.78256891e+00,
                              8.82051659e+00, 1.41107890e+01, 1.22583671e+01, 5.13032359e+00,
                              2.69225139e+00, 4.82047598e-01, 1.88848645e-01, 2.91443443e-01,
                              3.79402054e-01, 7.23990609e-01, -9.58000532e-03, 2.92052324e-03,
                              1.02806981e-01, 8.20572844e-01, 6.70964413e-01, 7.45799609e-01,
                              1.89975606e-01,  2.30399952e-01]])
        exp_q1 = np.array([[1.67361475e+01, 8.42109545e+00, 1.68730884e+01, 2.36916731e+00,
                            2.06331963e+01, 1.06012812e+00, -4.66966982e-01, 2.71688254e+00,
                            7.63263543e+00, 1.22226391e+01, 1.00350605e+01, 3.88442739e+00,
                            1.63481729e+00, 3.84132102e-01, 1.35541941e-01, 2.00318719e-01,
                            2.72138448e-01, 5.81642806e-01, -1.39945264e-02, -4.92872720e-03,
                            7.47292388e-02, 6.97803103e-01, 5.30049973e-01, 5.93822932e-01,
                            1.58109351e-01, 1.57896773e-01]])
        exp_q2 = np.array([[2.19076162e+01, 1.08469277e+01, 2.99008810e+01, 7.60033057e+00,
                            2.95542707e+01, 2.85509446e+00, 8.64178206e-02, 5.09496720e+00,
                            1.03884755e+01, 1.62589537e+01, 1.43980081e+01, 6.69946540e+00,
                            3.93536510e+00, 6.16108925e-01, 2.51929872e-01, 4.02400480e-01,
                            5.05848526e-01, 9.07586280e-01, -3.66793486e-03, 1.35925530e-02,
                            1.39003728e-01, 9.98875418e-01, 8.62296310e-01, 9.44274827e-01,
                            2.28821386e-01,  3.14790770e-01]])
        exp_uq = (exp_q2 - exp_q1) / 2

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")


class TestSQRModelPerDetector(TestCase):
    test_model_name = "050924-gradscan-only_cryorange1"

    def test_construction(self):
        model = md.SQRModelPerDetector(model_name=self.test_model_name, model_dir=model_dir)
        mod_name = 'model_detector_22'

        # Check the inputs for a model
        exp = ["R2L1GMES", "R2L2GMES", "R2L3GMES", "R2L4GMES", "R2L5GMES", "R2L6GMES", "R2L7GMES", "R2L8GMES",
               "R2M1GMES", "R2M2GMES", "R2M3GMES", "R2M4GMES", "R2M5GMES", "R2M6GMES", "R2M7GMES", "R2M8GMES"]
        actual = model.inputs_per_model[mod_name]
        self.assertListEqual(exp, actual)

        # Check the outputs for a model
        exp = ["INX2L22_gDsRt", "INX2L22_nDsRt"]
        actual = model.outputs_per_model[mod_name]
        self.assertListEqual(exp, actual)

        # Check that all cavities are listed as inputs
        # exp = [f"R2{z}{c}GMES" for z in "23456789ABCDEFGHIJKLMNOPQ" for c in "12345678"]
        exp = [f"2L{z:02d}-{c}" for z in range(2, 27) for c in "12345678"]
        actual = model.input_names
        self.assertListEqual(exp, actual)

        # Check that the proper index mapping is done for component models
        exp = [x for x in range(152, 168)]
        actual = model.input_indices_per_model[mod_name]
        self.assertListEqual(exp, actual)

    def test_model_all_zeros(self):
        model = md.SQRModelPerDetector(model_name=self.test_model_name, model_dir=model_dir)

        pred, uq = model.predict(np.zeros(shape=(200,)))
        exp = pd.read_csv(os.path.join(model.model_dir, "all_zeros_output.csv"), index_col=0)
        exp_pred = exp.loc["q50", :]
        exp_uq = (exp.loc["q84", :] - exp.loc["q16"]) / 2

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")

    def test_model_all_ones(self):
        model = md.SQRModelPerDetector(model_name=self.test_model_name, model_dir=model_dir)

        pred, uq = model.predict(np.ones(shape=(200,)))
        exp = pd.read_csv(os.path.join(model.model_dir, "all_ones_output.csv"), index_col=0)
        exp_pred = exp.loc["q50", :]
        exp_uq = (exp.loc["q84", :] - exp.loc["q16"]) / 2

        self.assertTrue(np.allclose(exp_pred, pred, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_pred}\nActual:\n{pred}")
        self.assertTrue(np.allclose(exp_uq, uq, atol=1e-3, rtol=1e-4), f"Expected:\n{exp_uq}\nActual:\n{uq}")
