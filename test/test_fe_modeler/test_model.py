import datetime
import json
import os
from unittest import TestCase
import sys

import numpy as np
import pandas as pd

# This makes the tests work from command line and IDE
sys.path.append(os.path.realpath(f"{os.path.dirname(__file__)}/../../src/fe_modeler"))
import fe_modeler.model as md
from fe_modeler.cavity import make_cavity_from_config, generate_cavities, CavityEncoder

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
                              1.89975606e-01, 2.30399952e-01]])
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
                            2.28821386e-01, 3.14790770e-01]])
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


class TestFEProblem(TestCase):
    def test_construction(self):
        model_name = "032924_gradscan_demos_may9-19_cryorange1"
        filename = os.path.join(os.path.dirname(__file__), "config.json")
        with open(filename, "r") as f:
            cfg = json.loads(f.read())
            cavities = {}
            for name in cfg['cavities'].keys():
                cavities[name] = make_cavity_from_config(cfg['cavities'][name])

        problem = md.FEProblem(model_name=model_name, cavities=cavities)

    def test_calculate_trip_rate(self):
        model_name = "032924_gradscan_demos_may9-19_cryorange1"
        filename = os.path.join(os.path.dirname(__file__), "config.json")
        with open(filename, "r") as f:
            cfg = json.loads(f.read())
            cavities = {}
            for name in cfg['cavities'].keys():
                cavities[name] = make_cavity_from_config(cfg['cavities'][name])

        problem = md.FEProblem(model_name=model_name, cavities=cavities)

        exp = 1013.5650614040378
        gradients = np.zeros(shape=(200,))
        gradients[0:3] = [10.2, 6.5, 15]
        result = problem.calculate_trip_rate(x=np.array(gradients), all_x=True)

        # calculate using individual cavity models.  These should equal each other if everything is happening correctly.
        alt_exp = 0.0
        for idx, name in enumerate(problem.cavity_config['all_input_names']):
            alt_exp += problem.all_cavities[name].calculate_trip_rate(float(gradients[idx]))

        self.assertAlmostEqual(exp, result, 3)
        self.assertAlmostEqual(alt_exp, result, 3)

    def test_calculate_trip_rates_speed(self):
        model_name = "032924_gradscan_demos_may9-19_cryorange1"
        filename = os.path.join(os.path.dirname(__file__), "may19_demo_config.json")
        with open(filename, "r") as f:
            cfg = json.loads(f.read())
            cavities = {}
            for name in cfg['cavities'].keys():
                cavities[name] = make_cavity_from_config(cfg['cavities'][name])

        problem = md.FEProblem(model_name=model_name, cavities=cavities)
        start = datetime.datetime.now()
        for i in range(100_000):
            problem.calculate_trip_rate(x=np.random.uniform(low=10, high=15, size=200), all_x=True)
        duration = (datetime.datetime.now() - start).total_seconds()
        print(f"100k calculations takes seconds {duration}")

        if duration > 1:
            self.fail("Typically takes < 1 second")

    def test_get_demo_trip_rates(self):
        model_name = "032924_gradscan_demos_may9-19_cryorange1"
        # cavities = generate_cavities(date=datetime.datetime.strptime("2024-05-19T13:00:00", "%Y-%m-%dT%H:%M:%S"),
        #                              linac_name="SL", deployment="ops", lower=-3, upper=0.5)
        print(os.getcwd())
        with open(os.path.join("test_fe_modeler", "may19_demo_config.json"), "r") as f:
            cfg = json.loads(f.read())
            cavities = {}
            for name in cfg['cavities'].keys():
                cavities[name] = make_cavity_from_config(cfg['cavities'][name])

        problem = md.FEProblem(model_name=model_name, cavities=cavities)

        baseline_gset = np.array(
            [6.40779, 7.19262, 0, 6.24218, 4, 0, 6.16191, 0, 12.7057, 11.3618, 11.1004, 8.71799, 4.85207, 5.62677,
             4.78483, 6.87417, 11, 10.7, 10, 12.4, 14, 13.8, 11.4, 10.7151, 5.95134, 5.90169, 6.6, 0, 6.1, 3.97703,
             5.98665, 7.9, 5.22777, 7.99344, 9.09072, 6.1, 6, 9.1, 6.9, 7.25133, 9.8, 0, 9, 10, 9.7, 9.5, 0, 0, 6.8,
             5.79717, 7.6, 7.00237, 6.58561, 6.14949, 8.37513, 7.39196, 10, 8, 12.5, 11, 11.2, 5, 13.776, 0, 11.4,
             11.3337, 0, 0, 8.3, 9.6, 11.5, 10, 8, 6.8, 6.6531, 7.25, 6.55, 8.14685, 6.43756, 6.16898, 4.7532, 7.15929,
             8.64268, 0, 10.5, 5.88983, 7.46299, 4.1, 7.24859, 8.13299, 8.5, 10.2, 9.8, 4.5, 9.2, 4.5, 6, 8.47313, 8.05,
             9.5, 8, 8.04205, 7.80162, 7.25, 9.5, 11, 9, 9.8, 6, 5, 13, 12.2464, 7, 11, 0, 8, 9.5, 8, 9, 7.4, 6.5,
             4.85801, 5.11098, 8.73373, 6.4, 5.99294, 5.2, 4.75, 0, 7.80425, 7.15395, 7.83582, 6.64592, 7.65, 8.21947,
             10.5, 8.82623, 8.18898, 8.04277, 6.86898, 8.37105, 7.73381, 7.64278, 8.28002, 8.13836, 5.70737, 7.8213,
             5.29832, 6.8213, 7.07353, 3.98631, 6.03889, 6.28302, 5.7204, 6.79489, 6.9, 3.52434, 5.13264, 5.5175,
             9.78544, 13, 18, 0, 14.2, 15.8, 21, 21, 18.5, 18, 17.5, 22.0, 14, 16.5, 17.5, 22, 21, 20.5, 19.5, 22, 19,
             20, 23, 0, 18.5, 7.8, 18, 21, 21, 19.5, 18.0, 21, 14, 10, 22, 16, 15.0, 16.5, 17, 21.2427, 20])
        baseline = np.array(
            [6.35, 7.16, 0.052, 6.165, 4.014, 0.042, 6.114, 0, 12.499, 11.263, 10.985, 8.667, 4.82, 5.544, 4.796, 6.616,
             10.845, 10.648, 10, 12.276, 13.833, 13.835, 11.342, 10.676, 5.899, 5.818, 6.535, 0, 6.084, 3.947, 5.867,
             7.873, 5.152, 7.868, 9.043, 6.045, 5.894, 8.98, 6.798, 7.197, 9.75, 0, 8.879, 9.995, 9.708, 9.4, 0.096, 0,
             6.743, 5.747, 7.495, 6.919, 6.536, 6.075, 8.328, 7.331, 9.831, 7.987, 12.373, 10.922, 11.1, 4.882, 13.614,
             0.091, 11.366, 11.325, 0, 0, 8.241, 9.454, 11.357, 9.9, 7.869, 6.757, 6.592, 7.191, 6.441, 8.046, 6.334,
             6.109, 4.729, 7.049, 8.615, 0.092, 10.378, 5.811, 7.358, 4.021, 7.127, 8.004, 8.361, 10.143, 9.692, 4.449,
             9.096, 4.441, 5.93, 8.409, 7.993, 9.387, 7.896, 7.866, 7.644, 7.198, 9.351, 10.856, 9.014, 9.723, 5.688,
             4.863, 12.868, 12.086, 6.904, 10.908, 0, 7.892, 9.41, 7.898, 8.954, 7.45, 6.406, 4.793, 5.101, 8.622,
             6.328, 5.922, 5.085, 4.723, 0, 7.807, 7.041, 7.782, 6.584, 7.536, 7.937, 10.324, 8.79, 8.126, 7.947, 6.783,
             8.29, 7.668, 7.596, 8.174, 8.17, 5.746, 7.862, 5.338, 6.874, 7.195, 4.031, 6.098, 6.249, 5.665, 6.694,
             6.818, 3.538, 5.094, 5.475, 9.701, 13.0037, 18.0043, 0.0262751, 14.1937, 15.8008, 20.9966, 20.9869,
             18.5005, 17.9947, 17.498, 22.0017, 14.0028, 16.5001, 17.4954, 22.0046, 21.0019, 20.5084, 19.5035, 22.0043,
             19.0066, 20.0025, 22.9971, 0.0185754, 18.5029, 7.79775, 18.0201, 20.9975, 20.9915, 19.4999, 17.9966,
             21.0062, 13.9957, 10.0071, 21.9945, 15.999, 15.0019, 16.4986, 16.9966, 21.2202, 20.0045])
        baseline_march29_may19_nsga = np.array(
            [0, 7.651, 0.052, 6.664, 4.012, 0.042, 6.623, 0, 12.998, 11.45, 11.462, 9.159, 5.31, 6.042, 5.286, 7.111,
             10.846, 10.649, 9.995, 12.277, 13.835, 13.842, 11.337, 11.158, 6.396, 6.3, 6.536, 0, 6.084, 4.447, 6.361,
             7.874, 5.649, 8.363, 9.541, 6.046, 5.895, 8.971, 6.798, 7.702, 9.75, 0, 8.879, 9.995, 9.709, 9.4, 0.096, 0,
             6.743, 6.233, 7.495, 7.409, 6.749, 6.563, 8.825, 7.824, 9.831, 7.988, 12.38, 10.928, 11.101, 4.883, 13.846,
             0.091, 11.36, 11.823, 0, 0, 8.242, 9.455, 11.351, 9.894, 7.869, 6.757, 7.084, 7.191, 6.441, 8.541, 6.831,
             6.604, 5.221, 7.535, 9.111, 0.092, 10.377, 6.306, 7.645, 4.021, 7.381, 8.338, 8.361, 10.143, 9.689, 4.449,
             9.291, 4.441, 5.93, 8.903, 7.993, 9.387, 7.896, 8.021, 8.147, 7.198, 9.344, 10.856, 9.014, 9.724, 5.689,
             4.864, 12.869, 12.453, 6.899, 10.909, 0, 7.893, 9.407, 7.899, 8.955, 7.45, 6.407, 5.29, 5.592, 9.127,
             6.326, 6.407, 5.086, 4.673, 0, 8.314, 7.556, 8.279, 7.082, 7.537, 8.439, 10.325, 9.289, 8.615, 7.593,
             7.167, 8.778, 8.126, 8.049, 8.675, 8.678, 6.247, 8.039, 5.852, 7.053, 7.716, 4.522, 6.596, 6.752, 6.166,
             7.18, 6.725, 4.048, 5.015, 5.97, 10.204, 13.0016, 17.9947, 0.0262751, 14.1794, 13.1059, 21.0002, 21.0039,
             18.1065, 18.0072, 14.5032, 21.695, 13.9994, 16.4962, 17.4983, 21.9908, 21.0068, 20.5064, 16.4971, 21.9948,
             15.9984, 19.9995, 23.0022, 0.0223857, 18.5008, 5.00126, 17.9918, 21.0018, 20.9986, 19.5011, 17.1967,
             21.0069, 13.9992, 7.00181, 21.995, 13.0095, 12.1984, 16.4971, 16.9974, 21.7415, 20.0002])
        march29_may14_greedy_constant = np.array(
            [0, 7.651, 0.052, 6.664, 4.012, 0.042, 6.623, 0, 12.998, 11.444, 11.467, 9.159, 5.31, 6.042, 5.286, 7.108,
             10.846, 10.649, 9.995, 12.277, 13.835, 13.836, 11.337, 11.158, 6.396, 6.3, 6.536, 0, 6.084, 4.447, 6.361,
             7.874, 5.649, 8.363, 9.541, 6.046, 5.895, 8.981, 6.798, 7.702, 9.75, 0, 8.879, 9.995, 9.709, 9.4, 0.096, 0,
             6.743, 6.23, 7.495, 7.409, 6.749, 6.563, 8.825, 7.824, 9.831, 7.988, 12.368, 10.928, 11.101, 4.883, 13.846,
             0.091, 11.366, 11.823, 0, 0, 8.242, 9.455, 11.351, 9.894, 7.869, 6.757, 7.084, 7.191, 6.441, 8.541, 6.828,
             6.604, 5.221, 7.535, 9.111, 0.092, 10.377, 6.306, 7.645, 4.021, 7.378, 8.382, 8.361, 10.143, 9.689, 4.449,
             9.291, 4.441, 5.93, 8.906, 7.993, 9.387, 7.896, 8.021, 8.147, 7.198, 9.344, 10.856, 9.014, 9.724, 5.689,
             4.864, 12.869, 12.453, 6.899, 10.909, 0, 7.893, 9.407, 7.899, 8.955, 7.45, 6.407, 5.29, 5.592, 9.127,
             6.326, 6.407, 5.086, 4.673, 0, 8.317, 7.556, 8.279, 7.082, 7.537, 8.439, 10.325, 9.304, 8.626, 7.593,
             7.167, 8.788, 8.126, 8.049, 8.689, 8.677, 6.247, 8.039, 5.852, 7.053, 7.719, 4.522, 6.596, 6.749, 6.166,
             7.18, 6.725, 4.048, 5.015, 5.97, 10.203, 13.002, 18.0005, 0.0262751, 14.2019, 12.9955, 20.9981, 21.0052,
             18.5121, 15.0004, 17.4306, 21.995, 13.9994, 13.4997, 17.499, 21.9997, 21.0079, 20.5064, 16.4975, 19.002,
             19.0013, 20.0007, 23.005, 0.0223857, 18.0958, 5.00506, 18.0004, 20.9986, 20.9997, 19.5023, 15.3039,
             20.9987, 13.9998, 9.99479, 22.0015, 12.9992, 13.9054, 16.5035, 16.9974, 21.7345, 19.9991])
        march29_may14_greedy_20_mev_loss = np.array(
            [0, 7.651, 0.052, 6.664, 4.012, 0.042, 6.623, 0, 12.998, 11.447, 11.462, 9.159, 5.31, 6.042, 5.289, 7.108,
             10.846, 10.649, 9.995, 12.277, 13.835, 13.842, 11.337, 11.158, 6.396, 6.3, 6.536, 0, 6.084, 4.447, 6.361,
             7.874, 5.649, 8.363, 9.541, 6.046, 5.895, 8.981, 6.798, 7.702, 9.75, 0, 8.879, 9.995, 9.709, 9.4, 0.096, 0,
             6.745, 6.23, 7.495, 7.409, 6.749, 6.563, 8.825, 7.824, 9.831, 7.988, 12.368, 10.928, 11.101, 4.883, 13.846,
             0.091, 11.366, 11.823, 0, 0, 8.242, 9.455, 11.351, 9.894, 7.869, 6.757, 7.084, 7.191, 6.441, 8.541, 6.828,
             6.604, 5.221, 7.535, 9.111, 0.092, 10.377, 6.306, 7.645, 4.021, 7.378, 8.382, 8.361, 10.143, 9.689, 4.449,
             9.291, 4.441, 5.93, 8.903, 7.993, 9.387, 7.896, 8.021, 8.147, 7.198, 9.344, 10.856, 9.014, 9.724, 5.689,
             4.864, 12.869, 12.453, 6.899, 10.909, 0, 7.893, 9.407, 7.899, 8.955, 7.45, 6.407, 5.29, 5.589, 9.123,
             6.326, 6.407, 5.086, 4.673, 0, 8.317, 7.556, 8.279, 7.082, 7.537, 8.439, 10.325, 9.304, 8.626, 7.593,
             7.167, 8.792, 8.126, 8.049, 8.689, 8.677, 6.247, 8.039, 5.852, 7.053, 7.719, 4.522, 6.596, 6.752, 6.166,
             7.18, 6.725, 4.048, 5.015, 5.97, 10.2, 13.0033, 18.0017, 0.0262751, 14.1981, 12.8015, 21.0044, 20.5034,
             15.5017, 14.9993, 14.4925, 22.0039, 13.9994, 13.5008, 16.6001, 22.0056, 21.0019, 20.4958, 16.4994, 19.0037,
             16.0025, 16.9994, 20.0008, 0.022862, 15.5004, 5.00422, 16.8991, 20.9932, 21.0024, 16.5023, 14.9872, 21.004,
             10.9994, 10.0032, 21.9999, 12.9999, 11.9998, 16.5035, 16.9974, 21.758, 19.9964])
        may9_nsga = np.array(
            [0, 7.649, 0.052, 6.664, 4.012, 0.042, 6.62, 0, 12.998, 11.447, 11.462, 9.159, 5.31, 6.042, 5.289, 7.111,
             10.846, 10.649, 9.995, 12.277, 13.835, 13.842, 11.337, 11.158, 6.396, 6.3, 6.536, 0, 6.084, 4.444, 6.358,
             7.874, 5.639, 8.363, 9.541, 6.046, 5.895, 8.981, 6.798, 7.699, 9.75, 0, 8.879, 9.995, 9.399, 9.4, 0.096, 0,
             6.743, 6.227, 7.495, 7.409, 6.749, 6.563, 8.825, 7.824, 9.831, 7.988, 12.38, 10.928, 11.101, 4.883, 13.846,
             0.091, 11.366, 11.816, 0, 0, 8.242, 9.455, 11.351, 9.894, 7.869, 6.757, 7.084, 7.191, 6.441, 8.541, 6.828,
             6.604, 5.221, 7.535, 9.111, 0.092, 10.377, 6.306, 7.645, 4.021, 7.381, 8.379, 8.361, 10.143, 9.689, 4.449,
             9.291, 4.441, 5.93, 8.903, 7.993, 9.376, 7.896, 8.021, 8.147, 7.198, 9.344, 10.856, 9.014, 9.724, 5.689,
             4.864, 12.869, 12.453, 6.899, 10.909, 0, 7.893, 9.407, 7.899, 8.955, 7.45, 6.407, 5.29, 5.592, 9.127,
             6.326, 6.407, 4.903, 4.673, 0, 8.317, 7.556, 8.279, 7.085, 7.537, 8.439, 10.221, 9.304, 8.626, 7.593,
             7.167, 8.788, 8.126, 8.049, 8.672, 8.665, 6.247, 8.039, 5.852, 7.053, 7.719, 4.522, 6.593, 6.752, 6.16,
             7.162, 6.725, 4.048, 5.015, 5.968, 10.2, 13.0025, 16.4302, 0.0262751, 14.1635, 12.826, 20.9887, 21.0006,
             16.02, 18.0093, 14.5017, 21.5986, 13.9994, 16.4929, 17.499, 21.9917, 21.0025, 20.5051, 16.5021, 22.002,
             16.2166, 19.9812, 23.0005, 0.0223857, 18.4966, 5.01223, 17.9978, 20.997, 20.9975, 19.4957, 16.9483, 21.004,
             13.9974, 9.5044, 21.9902, 13.0088, 13.7187, 16.4915, 16.9974, 21.7326, 20.0034])
        may9_greedy_constant_energy = np.array(
            [0, 7.651, 0.052, 6.664, 4.012, 0.042, 6.623, 0, 12.998, 11.45, 11.462, 9.159, 5.31, 6.042, 5.286, 7.111,
             10.846, 10.649, 9.995, 12.277, 13.835, 13.842, 11.337, 11.158, 6.396, 6.3, 6.536, 0, 6.084, 4.447, 6.361,
             7.874, 5.649, 8.363, 9.541, 6.046, 5.895, 8.971, 6.798, 7.702, 9.75, 0, 8.879, 9.995, 9.709, 9.4, 0, 0,
             6.743, 6.233, 7.495, 7.409, 6.749, 6.563, 8.825, 7.824, 9.831, 7.988, 12.38, 10.928, 11.101, 4.883, 13.846,
             0.091, 11.36, 11.823, 0, 0, 8.242, 9.455, 11.351, 9.894, 7.869, 6.757, 7.084, 7.191, 6.441, 8.541, 6.831,
             6.604, 5.221, 7.535, 9.111, 0.092, 10.377, 6.306, 7.645, 4.021, 7.381, 8.338, 8.361, 10.143, 9.689, 4.449,
             9.291, 4.441, 5.93, 8.903, 7.993, 9.387, 7.896, 8.021, 8.147, 7.198, 9.344, 10.856, 9.014, 9.724, 5.689,
             4.864, 12.869, 12.453, 6.899, 10.909, 0, 7.893, 9.407, 7.899, 8.955, 7.45, 6.407, 5.29, 5.592, 9.127,
             6.326, 6.407, 5.086, 4.673, 0, 8.314, 7.556, 8.279, 7.082, 7.537, 8.439, 10.325, 9.289, 8.615, 7.593,
             7.167, 8.778, 8.126, 8.049, 8.675, 8.678, 6.247, 8.039, 5.852, 7.053, 7.716, 4.522, 6.596, 6.752, 6.166,
             7.18, 6.725, 4.048, 5.015, 5.97, 10.204, 13.0016, 17.9947, 0.0262751, 14.2058, 13.1059, 21.0002, 21.0071,
             18.0949, 18.0088, 14.493, 21.6994, 13.9994, 16.494, 17.5115, 22.0011, 21.015, 20.5071, 16.4971, 22.007,
             15.9984, 19.9995, 23.0022, 0.0223857, 18.5008, 5.00126, 17.9918, 21.0018, 20.9986, 19.4999, 17.1967,
             20.995, 13.9992, 7.00181, 21.995, 12.9985, 12.1984, 16.4971, 16.9974, 21.7466, 20.0002])
        march29_may19_nsga = np.array(
            [0, 8.147, 0.052, 7.02, 4.012, 0.042, 7.123, 0, 13.496, 11.447, 11.935, 9.447, 5.741, 6.316, 5.765, 7.591,
             10.846, 10.649, 9.995, 12.277, 13.835, 13.842, 11.338, 11.337, 6.638, 6.788, 6.536, 0, 6.084, 4.867, 6.765,
             7.873, 5.916, 8.761, 10.03, 6.046, 5.895, 8.981, 6.798, 8.194, 9.75, 0, 8.879, 9.982, 9.709, 9.4, 0.096, 0,
             6.741, 6.713, 7.495, 7.703, 6.749, 7.006, 9.318, 8.326, 9.831, 7.988, 12.379, 10.928, 11.101, 4.883,
             13.852, 0.091, 11.366, 12.319, 0, 0, 8.242, 9.455, 11.351, 9.894, 7.869, 6.757, 7.586, 7.191, 6.441, 9.045,
             7.192, 6.928, 5.566, 7.974, 9.602, 0.092, 10.377, 6.804, 7.645, 4.023, 7.381, 8.382, 8.361, 10.143, 9.689,
             4.449, 9.287, 4.441, 5.93, 9.4, 7.993, 9.387, 7.896, 8.021, 8.647, 7.195, 9.344, 10.856, 9.014, 9.724,
             5.689, 4.864, 12.869, 12.452, 6.899, 10.909, 0, 7.893, 9.407, 7.899, 8.955, 7.45, 6.407, 5.721, 5.871,
             9.623, 6.326, 6.891, 5.086, 4.673, 0, 8.833, 8.061, 8.777, 7.528, 7.533, 8.952, 10.325, 9.364, 8.543,
             7.593, 7.166, 8.802, 8.126, 8.049, 8.693, 9.181, 6.539, 8.039, 6.366, 7.053, 8.228, 5.015, 7.103, 7.244,
             6.657, 7.673, 6.724, 4.487, 5.015, 6.454, 10.213, 12.9996, 17.9928, 0.0232097, 14.1668, 11.6571, 21.0038,
             20.9947, 18.4503, 15.0042, 14.9959, 21.9917, 14.0004, 13.4997, 17.5005, 21.9947, 21.0052, 20.5018, 13.6479,
             19.2525, 16.4971, 20.0013, 23.0005, 0.0204805, 16.1214, 5.00295, 17.9958, 20.99, 21.0002, 19.5011, 15.2448,
             20.9905, 13.9986, 7.49869, 22.0037, 10.0001, 12.1246, 16.4858, 16.9981, 21.9904, 20.0013])

        # Test values were generated using LEMSim after fixing all but one cavity and setting the energy to put the last
        # cavity where it should be.

        print("Based on GMES unless otherwise specified.")
        print("baseline", problem.calculate_trip_rate(x=baseline, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=baseline, all_x=True), 31.2516 / 8.0, places=2)

        print("baseline (GSET)", problem.calculate_trip_rate(x=baseline_gset, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=baseline_gset, all_x=True), 34.1323 / 8.0, places=2)

        print("march29_may14_greedy_constant", problem.calculate_trip_rate(x=march29_may14_greedy_constant, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=march29_may14_greedy_constant, all_x=True), 55.4683/ 8.0,
                               places=2)

        print("march29_may14_greedy_20_mev_loss",
              problem.calculate_trip_rate(x=march29_may14_greedy_20_mev_loss, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=march29_may14_greedy_20_mev_loss, all_x=True),
                               55.4571 / 8.0, places=2)

        print("may9_nsga", problem.calculate_trip_rate(x=may9_nsga, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=may9_nsga, all_x=True), 55.3315/8.0, places=2)

        print("may9_greedy_constant_energy", problem.calculate_trip_rate(x=may9_greedy_constant_energy, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=may9_greedy_constant_energy, all_x=True), 55.333/8.0, places=2)

        print("baseline_march29_may19_nsga", problem.calculate_trip_rate(x=baseline_march29_may19_nsga, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=baseline_march29_may19_nsga, all_x=True), 55.333 / 8.0,
                               places=2)

        print("march29_may19_nsga", problem.calculate_trip_rate(x=march29_may19_nsga, all_x=True))
        self.assertAlmostEqual(problem.calculate_trip_rate(x=march29_may19_nsga, all_x=True), 92.5246/8.0, places=2)