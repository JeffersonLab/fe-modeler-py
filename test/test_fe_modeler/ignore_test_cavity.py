from unittest import TestCase
import pandas as pd
import sys
sys.path.append(r"C:\Users\adamc\Dropbox\jlab\ai-field-emission\software-development\fe-modeler-py\src\fe_modeler")

from fe_modeler.cavity import Cavity, make_cavity
from fe_modeler.util import convert_epics_to_ced_name, convert_ced_to_epics_name


class TestCavity(TestCase):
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

    def test_make_cavity1(self):
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGSETMax': 11.1, 'CavityType': 'C100'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5, upper=11.1,
                     cavity_type="C100")
        result = make_cavity(mya_df=df, element=element, lower=None, upper=None)
        self.assertEqual(exp, result)

    def test_make_cavity2(self):
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGSETMax': 11.1, 'CavityType': 'C100'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=5.1, upper=21.2,
                     cavity_type="C100")
        result = make_cavity(mya_df=df, element=element, lower=5.0, upper=11.1)
        self.assertEqual(exp, result)

    def test_make_cavity1(self):
        df = pd.DataFrame({"R1M1GSET": [10.1], "R1M1GSET.DRVH": [11.2]})
        element = {"name": "1L22-1", 'properties': {'OpsGSETMax': 11.1, 'CavityType': 'C50'}}

        exp = Cavity(name="1L22-1", epics_name="R1M1", gset=10.1, odvh=11.1, drvh=11.2, lower=3.0, upper=11.1,
                     cavity_type="C50")
        result = make_cavity(mya_df=df, element=element, lower=None, upper=None)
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
