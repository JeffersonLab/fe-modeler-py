from datetime import datetime
from typing import Dict

import epics
from pyced.ced import CED
import mya_getter as mg


class Detector:

    def __init__(self, name: str, epics_name: str, gamma_init: float, neutron_init: float, connect: bool = False):
        self.name = name
        self.epics_name = epics_name
        self.gamma_init = gamma_init
        self.neutron_init = neutron_init

        if connect:
            self.gamma_pv = epics.PV(f"{epics_name}_gDsRt")
            self.neutron_pv = epics.PV(f"{epics_name}_nDsRt")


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
    elements = c.query_inventory(types=["NeutronDetector"], name_ng=[f"INX{linac}L*"])

    pvlist = []
    for elem in elements:
        prefix = elem['name']
        pvlist.append(f"{prefix}_gDsRt")
        pvlist.append(f"{prefix}_nDsRt")

    query = mg.MySamplerQuery(start=date, interval="1s", num_samples=1, deployment=deployment, pvlist=pvlist)
    df = mg.mya.mysampler.mySamplerWeb(query=query)

    out = {}
    for elem in elements:
        detector = Detector(name=elem['name'], epics_name=elem['name'], gamma_init=df[f"{elem['name']}_gDsRt"],
                            neutron_init=df[f"{elem['name']}_nDsRt"])
        out[detector.name] = detector

    return out
