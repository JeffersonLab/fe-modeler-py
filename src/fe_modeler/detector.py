import json
from datetime import datetime
from typing import Dict, Any

import epics
import pandas as pd
from pyced.ced import CED
import mya_getter as mg


class Detector:

    def __init__(self, name: str, epics_name: str, gamma_init: float, neutron_init: float, connect: bool = False):
        self.name = name
        self.epics_name = epics_name
        self.gamma_init = float(gamma_init)
        self.neutron_init = float(neutron_init)

        if connect:
            self.gamma_pv = epics.PV(f"{epics_name}_gDsRt")
            self.neutron_pv = epics.PV(f"{epics_name}_nDsRt")


def make_detector_from_config(cfg: Dict[str, Any]):
    return Detector(name=cfg['name'], epics_name=cfg['epics_name'], gamma_init=cfg['gamma_init'],
                    neutron_init=cfg['neutron_init'])


def generate_detectors(date: datetime, linac_name: str = "NL", deployment: str = "ops") -> Dict[str, Detector]:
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

    c = CED()
    elements = c.query_inventory(types=["NeutronDetector"], name_ng=[f"INX{linac}L*"], ced='history',
                                 wrkspc=f"{date.strftime('%Y-%m-%d %H:%M:%S')}")

    pvlist = []
    for elem in elements:
        prefix = elem['name']
        pvlist.append(f"{prefix}_gDsRt")
        pvlist.append(f"{prefix}_nDsRt")

    query = mg.MySamplerQuery(start=date, interval="1s", num_samples=1, deployment=deployment, pvlist=pvlist)
    df = mg.mya.mysampler.mySamplerWeb(query=query)

    out = {}
    for elem in elements:
        gamma_init = pd.to_numeric(df[f"{elem['name']}_gDsRt"], errors='coerce').astype(float).values[0]
        neutron_init = pd.to_numeric(df[f"{elem['name']}_nDsRt"], errors='coerce').astype(float).values[0]
        detector = Detector(name=elem['name'], epics_name=elem['name'], gamma_init=gamma_init,
                            neutron_init=neutron_init)
        out[detector.name] = detector

    return out


class DetectorEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Detector):
            return {"name": obj.name, "epics_name": obj.epics_name, "gamma_init": obj.gamma_init,
                    "neutron_init": obj.neutron_init}
        print(obj, type(obj))
        return json.JSONEncoder.default(self, obj)
