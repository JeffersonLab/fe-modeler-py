from unittest import TestCase
import pandas as pd
import os
import sys
# This makes the tests work from command line and IDE
sys.path.append(os.path.realpath(f"{os.path.dirname(__file__)}/../../src/fe_modeler"))

from fe_modeler.cavity import Cavity, make_cavity
from fe_modeler.util import convert_epics_to_ced_name, convert_ced_to_epics_name


class TestCavity(TestCase):

    def test_init_C100(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for C100
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="C100")
        self.assertAlmostEquals(cav.lower, 5.0)
        self.assertAlmostEquals(cav.upper, 11.1)

    def test_init_C75(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for C75
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="C75")
        self.assertAlmostEquals(cav.lower, 5.0)
        self.assertAlmostEquals(cav.upper, 11.1)

    def test_init_C25(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for C25
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="C25")
        self.assertAlmostEquals(cav.lower, 3.0)
        self.assertAlmostEquals(cav.upper, 11.1)

    def test_init_C50(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for C50
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="C50")
        self.assertAlmostEquals(cav.lower, 3.0)
        self.assertAlmostEquals(cav.upper, 11.1)

    def test_init_C50T(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for C50T
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="C50T")
        self.assertAlmostEquals(cav.lower, 3.0)
        self.assertAlmostEquals(cav.upper, 11.1)

    def test_init_P1R(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for P1R
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="P1R")
        self.assertAlmostEquals(cav.lower, 5.0)
        self.assertAlmostEquals(cav.upper, 11.1)

    def test_init_F100(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for F100
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="F100")
        self.assertAlmostEquals(cav.lower, 5.0)
        self.assertAlmostEquals(cav.upper, 11.1)

    def test_init_other_types(self):
        # Test that control system bounds are respected for upper and lower with odvh and drvh defined for F100
        self.assertRaises(ValueError, Cavity, name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1,
                          drvh=11.2, lower=0.5, upper=21.2, cavity_type="asdfasdf")

    def test_equality(self):

        # Two of the same
        c1 = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5, upper=11.1,
                    cavity_type="C100")
        c5 = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5, upper=11.1,
                    cavity_type="C100")

        # Similar but different in one way
        c2 = Cavity(name="1L22-2", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5, upper=11.1,
                    cavity_type="C100")
        c3 = Cavity(name="1L22-1", epics_name="R1M1", gset=10.0, odvh=11.1, drvh=11.2, lower=5, upper=11.1,
                    cavity_type="C100")
        c4 = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5, upper=11.1,
                    cavity_type="C50")

        self.assertNotEqual(c1, c2)
        self.assertNotEqual(c1, c3)
        self.assertNotEqual(c1, c4)
        self.assertEqual(c1, c5)

    def test_calculate_trip_rate1(self):
        # Test that a cavity without trip model parameters always return 0 trips per shift
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="C25")
        exp = 0
        self.assertEqual(exp, cav.calculate_trip_rate())
        self.assertEqual(exp, cav.calculate_trip_rate(10))
        self.assertEqual(exp, cav.calculate_trip_rate(-1))

    def test_calculate_trip_rate2(self):
        # Test that a cavity with trip model parameters returns the expected trips per shift
        cav = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=0.5, upper=21.2,
                     cavity_type="C25", trip_slope=5, trip_offset=10)
        # Uses cavity's gradient of 10.1
        exp = 0.20609015883751566
        result = cav.calculate_trip_rate()
        self.assertEqual(exp, result)
        # Should be one trip per shift when gradient is at trip_offset.  Converted to per hour from per eight-hours.
        exp = 0.125
        result = cav.calculate_trip_rate(10)
        self.assertEqual(exp, result)
        exp = 0
        result = cav.calculate_trip_rate(0)
        self.assertEqual(exp, result)
        exp = 2753.3082243508397
        result = cav.calculate_trip_rate(12)
        self.assertEqual(exp, result)


    def test_make_cavity1(self):
        # Test that a basic cavity creation works.  No upper or lower range defined, just whatever the cavity could
        # support based on the control system settings
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGsetMax': 11.1, 'CavityType': 'C100'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5, upper=11.1,
                     cavity_type="C100")
        result = make_cavity(mya_df=df, element=element, lower_range=None, upper_range=None)
        self.assertEqual(exp, result)

    def test_make_cavity2(self):
        # Test that the lower range takes precedent when within control system limits and that upper range is ignored if
        # out of control system limits.
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGsetMax': 11.1, 'CavityType': 'C100'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5.1, upper=21.2,
                     cavity_type="C100")
        result = make_cavity(mya_df=df, element=element, lower_range=-5.0, upper_range=1000)
        self.assertEqual(exp, result)

    def test_make_cavity3(self):
        # Test that the upper range takes precedent when within control system limits and that lower range is ignored if
        # out of control system limits.
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGsetMax': 11.1, 'CavityType': 'C100'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5.0, upper=10.6,
                     cavity_type="C100")
        result = make_cavity(mya_df=df, element=element, lower_range=-100.0, upper_range=0.5)
        self.assertEqual(exp, result)

    def test_make_cavity4(self):
        # Test that the both upper and lower range take precedent if within control system limits
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGsetMax': 11.1, 'CavityType': 'C100'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=9.1, upper=10.6,
                     cavity_type="C100")
        result = make_cavity(mya_df=df, element=element, lower_range=-1.0, upper_range=0.5)
        self.assertEqual(exp, result)

    def test_make_cavity5(self):
        # Test that the upper range takes precedent when within control system limits and that lower range is ignored if
        # out of control system limits.  Check for C50 since different bounds apply.
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGsetMax': 11.1, 'CavityType': 'C50'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=3.0, upper=10.6,
                     cavity_type="C50")
        result = make_cavity(mya_df=df, element=element, lower_range=-100.0, upper_range=0.5)
        self.assertEqual(exp, result)


    def test_convert_ced_to_epics_name(self):
        self.assertEqual("R177", convert_ced_to_epics_name("1L07-7"))
        self.assertEqual("R277", convert_ced_to_epics_name("2L07-7"))
        self.assertEqual("R1C7", convert_ced_to_epics_name("1L12-7"))
        self.assertEqual("R2Q2", convert_ced_to_epics_name("2L26-2"))

    def test_convert_epics_to_ced_name(self):
        self.assertEqual("1L07-7", convert_epics_to_ced_name("R177"))
        self.assertEqual("2L07-7", convert_epics_to_ced_name("R277"))
        self.assertEqual("1L12-7", convert_epics_to_ced_name("R1C7"))
        self.assertEqual("2L26-2", convert_epics_to_ced_name("R2Q2"))
