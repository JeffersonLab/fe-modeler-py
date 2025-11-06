import json
import numpy as np
from datetime import datetime
from typing import Dict, Optional, Any

import pandas as pd
import epics
import mya_getter as mg
from pyced.ced import CED

from util import convert_ced_to_epics_name


class Cavity:

    def __init__(self, name: str, epics_name: str, gset: float, odvh: float, drvh: float,
                 lower: Optional[float], upper: Optional[float], cavity_type: str, locked: bool = False, connect=False,
                 trip_offset: Optional[float] = None, trip_slope: Optional[float] = None):
        self.name = name
        self.epics_name = epics_name
        self.gset = float(gset)
        self.lower = lower
        self.upper = upper
        self.trip_offset = float(trip_offset) if trip_offset is not None else None
        self.trip_slope = float(trip_slope) if trip_slope is not None else None

        self.locked = locked
        if self.gset == 0:
            self.locked = True

        # Guaranteed that odvh != None, is less than drvh, and is a float.  This matters elsewhere.
        self.odvh = float(odvh)
        self.drvh = float(drvh)
        if self.odvh > self.drvh:
            self.odvh = self.drvh

        self.cavity_type = cavity_type
        if cavity_type in ("C25", "C50", "C50T"):
            self.gset_min = 3.0
            self.length = 0.5
        elif cavity_type in ("C75", "C100", "F100", "P1R"):
            self.gset_min = 5.0
            self.length = 0.7
        else:
            raise ValueError(f"{self.name}: Unsupported type")

        if self.locked:
            self.lower = self.gset
            self.upper = self.gset
        else:
            if self.lower is None:
                self.lower = self.gset_min
            elif self.lower < self.gset_min:
                self.lower = self.gset_min

            # We've already made sure that odvh != None and odvh <= drvh.
            if self.upper is None:
                self.upper = self.odvh
            else:
                if self.upper > self.odvh:
                    self.upper = self.odvh

        # Could have been passed in as integers
        self.lower = float(self.lower)
        self.upper = float(self.upper)

        # PVs that can be queried to get current control system values
        if connect:
            self.gset_pv = epics.PV(f"{epics_name}GSET")
            self.odvh_pv = epics.PV(f"{epics_name}ODVH")
            self.drvh_pv = epics.PV(f"{epics_name}GSET.DRVH")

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

    def calculate_energy(self, gradient: float):
        return self.length * gradient

    def calculate_trip_rate(self, gradient: Optional[float] = None):
        if gradient is None:
            gradient = self.gset
        if gradient <= 0 or self.trip_slope is None or self.trip_offset is None or self.trip_slope <= 0 :
            return 0.0
        else:
            return np.exp(self.trip_slope * (gradient - self.trip_offset)) / 8.0


    @staticmethod
    def get_pv(pv):
        """Get the PV value or raise an exception."""
        val = pv.get()
        if val is None:
            raise RuntimeError(f"Failed to get PV {pv.pvname}")
        return val

    # noinspection PyRedeclaration
    def __str__(self):
        """Produce a human-readable string than mimics JSON formatting.  Useful for debugging."""
        return ascii(self.__dict__)


class CavityEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Cavity):
            return {"name": obj.name, "epics_name": obj.epics_name, "gset": obj.gset, "gset_lower": obj.lower,
                    "gset_upper": obj.upper, "odvh": obj.odvh, "drvh": obj.drvh, "locked": obj.locked,
                    "cavity_type": obj.cavity_type, 'trip_slope': obj.trip_slope, 'trip_offset': obj.trip_offset}
        return json.JSONEncoder.default(self, obj)


def make_cavity_from_config(cfg: Dict[str, Any]) -> Cavity:
    trip_slope = cfg['trip_slope'] if 'trip_slope' in cfg else None
    trip_offset = cfg['trip_offset'] if 'trip_offset' in cfg else None
    return Cavity(name=cfg['name'], epics_name=cfg['epics_name'], gset=cfg['gset'], odvh=cfg['odvh'], drvh=cfg['drvh'],
                  lower=cfg['gset_lower'], upper=cfg['gset_upper'], locked=cfg['locked'],
                  cavity_type=cfg['cavity_type'], trip_slope=trip_slope, trip_offset=trip_offset)


def make_cavity(mya_df: pd.DataFrame, element: dict, lower_range: Optional[float],
                upper_range: Optional[float]) -> Cavity:
    """Create a cavity from MYA and CED data.

    Args:
        mya_df: A DataFrame containing GMES and GMES.DRVH PV data
        element: The cavity element from a CED inventory query
        lower_range: GSET-relative lower bound for optimization problem
        upper_range: GSET-relative upper bound for optimization problem
    """

    name = element['name']
    epics_name = convert_ced_to_epics_name(name)
    gset = mya_df.loc[0, f"{epics_name}GSET"]
    drvh = mya_df.loc[0, f"{epics_name}GSET.DRVH"]
    cavity_type = element['properties']['CavityType']

    odvh = drvh
    if 'OpsGsetMax' in element["properties"].keys():
        odvh = float(element["properties"]["OpsGsetMax"])
    locked = False
    if 'Bypassed' in element["properties"].keys():
        locked = True
    if 'TunerBad' in element["properties"].keys():
        locked = True
    if gset == 0:
        locked = True
    trip_offset = element["properties"]["TripOffset"] if "TripOffset" in element["properties"].keys() else None
    trip_slope = element["properties"]["TripSlope"] if "TripSlope" in element["properties"].keys() else None

    lb = lower_range
    if lb is not None:
        lb = gset + lb

    ub = upper_range
    if ub is not None:
        ub = gset + ub
        if ub > odvh:
            ub = odvh

    return Cavity(name=name, epics_name=epics_name, gset=gset, odvh=odvh, drvh=drvh, lower=lb, upper=ub,
                  cavity_type=cavity_type, locked=locked, trip_slope=trip_slope, trip_offset=trip_offset)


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
    elements = c.query_inventory(types=["CryoCavity"], name_ng=[f"{linac}L*"], ced='history',
                                 wrkspc=f"{date.strftime('%Y-%m-%d %H:%M:%S')}")

    out = {}
    for elem in elements:
        cavity = make_cavity(mya_df=df, element=elem, lower_range=lower, upper_range=upper)
        out[cavity.name] = cavity

    return out
