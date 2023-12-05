import json
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import epics
import mya_getter as mg
from pyced.ced import CED


def convert_ced_to_epics_name(name):
    zone_map = {
        '02': '2', '03': '3', '04': '4', '05': '5', '06': '6',
        '07': '7', '08': '8', '09': '9', '10': 'A',
        '11': 'B', '12': 'C', '13': 'D', '14': 'E',
        '15': 'F', '16': 'G', '17': 'H', '18': 'I',
        '19': 'J', '20': 'K', '21': 'L', '22': 'M',
        '23': 'N', '24': 'O', '25': 'P', '26': 'Q'
    }

    linac = name[0:1]
    zone = zone_map[name[2:4]]
    cav = name[5:6]

    return f"R{linac}{zone}{cav}"


def convert_epics_to_ced_name(name: str) -> str:
    zone_map = {
        '2': '02', '3': '03', '4': '04', '5': '05', '6': '06',
        '7': '07', '8': '08', '9': '09', 'A': '10',
        'B': '11', 'C': '12', 'D': '13', 'E': '14',
        'F': '15', 'G': '16', 'H': '17', 'I': '18',
        'J': '19', 'K': '20', 'L': '21', 'M': '22',
        'N': '23', 'O': '24', 'P': '25', 'Q': '26'
    }

    linac = name[1]
    zone = zone_map[name[2]]
    cavity = name[3]

    return f"{linac}L{zone}-{cavity}"


class Cavity:

    def __init__(self, name: str, epics_name: str, gset: float, odvh: float, drvh: float, lower: float, upper: float,
                 cavity_type: str, locked: bool = False, connect=False):
        self.name = name
        self.epics_name = epics_name
        self.gset = gset
        self.odvh = odvh
        self.drvh = drvh
        self.lower = lower
        self.upper = upper

        self.locked = locked
        if self.gset == 0:
            self.locked = True

        self.cavity_type = cavity_type
        if cavity_type in ("C25", "C50", "C50T"):
            self.gset_min = 3.0
        elif cavity_type in ("C75", "C100", "F100", "P1R"):
            self.gset_min = 5.0
        else:
            raise ValueError(f"{self.name}: Unsupported type")

        if self.lower is None:
            self.lower = self.gset_min

        # PVs that can be queried to get current control system values
        if connect:
            self.gset_pv = epics.PV(f"{epics_name}GSET")
            self.odvh_pv = epics.PV(f"{epics_name}ODVH")
            self.drvh_pv = epics.PV(f"{epics_name}GSET.DRVH")

        if self.upper is None:
            if self.odvh is not None:
                self.upper = self.odvh
            elif self.drvh is not None:
                self.upper = self.drvh

    def update_to_epics_values(self, update_min: bool = False):
        # Each will raise exception if no value returned.  Query all before updating
        gset = Cavity.get_pv(self.gset_pv)
        odvh = Cavity.get_pv(self.odvh_pv)
        drvh = Cavity.get_pv(self.drvh_pv)

        self.gset = gset
        self.odvh = odvh
        self.upper = min(odvh, drvh)

        if self.gset == 0:
            self.locked = True

        if update_min:
            self.lower = self.gset_min

    def __str__(self):
        return ascii(self.__dict__)

    def __repr__(self):
        return self.__str__()


    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Cavity):
            return False

        if self.name != o.name:
            return False
        if self.epics_name != o.epics_name:
            return False
        if self.gset != o.gset:
            return False
        if self.odvh != o.odvh:
            return False
        if self.drvh != o.drvh:
            return False
        if self.lower != o.lower:
            return False
        if self.upper != o.upper:
            return False
        if self.gset_min != o.gset_min:
            return False
        if self.cavity_type != o.cavity_type:
            return False
        if self.locked != o.locked:
            return False

        return True

    @staticmethod
    def get_pv(pv):
        """Get the PV value or raise an exception."""
        val = pv.get()
        if val is None:
            raise RuntimeError(f"Failed to get PV {pv.pvname}")
        return val

    def __str__(self):
        return ascii(self.__dict__)


class CavityEncoder(json.JSONEncoder):
    def default(self, obj: Cavity):
        return {"name": obj.name, "epics_name": obj.epics_name, "gset": obj.gset, "gset_lower": obj.lower,
                "gset_upper": obj.upper, "odvh": obj.odvh, "drvh": obj.drvh, "locked": obj.locked,
                "cavity_type": obj.cavity_type}


def write_config(filename: str, cavities: Dict[str, Cavity]):
    cfg = json.dumps(cavities, indent=2, cls=CavityEncoder)
    print(cfg)
    # with open(filename, "w") as f:
    #     f.write(cfg)


def make_cavity(mya_df: pd.DataFrame, element: dict, lower: Optional[float],
                upper: Optional[float]) -> Cavity:
    """Create a cavity from MYA and CED data.

    Args:
        mya_df: A DataFrame containing GMES and GMES.DRVH PV data
        element: The cavity element from a CED inventory query
        lower: GSET-relative lower bound for optimization problem
        upper: GSET-relative upper bound for optimization problem
    """

    name = element['name']
    epics_name = convert_ced_to_epics_name(name)
    gset = mya_df.loc[0, f"{epics_name}GSET"]
    drvh = mya_df.loc[0, f"{epics_name}GSET.DRVH"]
    cavity_type = element['properties']['CavityType']

    odvh = drvh
    if 'OpsGSETMax' in element["properties"].keys():
        odvh = element["properties"]["OpsGSETMax"]
    locked = False
    if 'Bypassed' in element["properties"].keys():
        locked = True
    if 'TunerBad' in element["properties"].keys():
        locked = True
    if gset == 0:
        locked = True

    lb = lower
    if lb is not None:
        lb = gset + lb

    ub = upper
    if ub is not None:
        ub = gset + ub

    return Cavity(name=name, epics_name=epics_name, gset=gset, odvh=odvh, drvh=drvh, lower=lb, upper=ub,
                  cavity_type=cavity_type, locked=locked)


def generate_cavities(date: datetime, linac_name: str = "NL", deployment: str = "ops", lower: Optional[float] = None,
                      upper: Optional[float] = None) -> Dict[str, Cavity]:
    """Generate a set of cavities from MYA and CED data for a given point in time.

    Arg:
        date: The time for which to base the configuration on
        linac_name: The short name for a linac (NL, SL)
        deployment: Which mya deployment to query
        lower: The lower bound relative to a cavity's initial gradient
        upper: The upper bound relative to a cavity's initial gradient
    """
    if linac_name == "NL":
        linac = "1"
    elif linac_name == "SL":
        linac = "2"
    else:
        raise ValueError(f"Unsupported linac {linac_name}")

    pvlist = []
    for z in '23456789ABCDEFGHIJKLMNOPQ':
        for c in '12345678':
            pvlist.append(f"R{linac}{z}{c}GSET")
            pvlist.append(f"R{linac}{z}{c}GSET.DRVH")

    query = mg.MySamplerQuery(start=date, interval="1s", num_samples=1, deployment=deployment, pvlist=pvlist)
    df = mg.mya.mysampler.mySamplerWeb(query=query)

    for pv in pvlist:
        df[pv] = pd.to_numeric(df[pv], errors='coerce')
    if df.isna().any().any():
        raise RuntimeError(f"Found PVs with missing values in {deployment} deployment.  {df.columns[df.isna().any()]}")

    c = CED()
    elements = c.query_inventory(types=["CryoCavity"], name_ng=[f"{linac}L*"])

    out = {}
    for elem in elements:
        cavity = make_cavity(mya_df=df, element=elem, lower=lower, upper=upper)
        out[cavity.name] = cavity

    return out

