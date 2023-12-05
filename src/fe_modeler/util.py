import pathlib
from typing import List, Tuple

import numpy as np
import pandas as pd

PARENT_DIR = pathlib.Path(__file__).parent.parent.as_posix()
APP_ROOT = f'{PARENT_DIR}/..'
MODEL_DIR = f'{APP_ROOT}/models'


def get_initial_gsets() -> np.ndarray:
    """Get the gsets that represent the starting point of our optimization."""
    gsets = pd.read_csv(f"{APP_ROOT}/data/gsets.txt", header=None, sep='\t', index_col=0).T.values.reshape(32)
    return gsets


def get_initial_radiation() -> Tuple[np.ndarray, np.ndarray]:
    """Get the radiation number associated with our initial gradients"""
    g_init = pd.read_csv(f"{APP_ROOT}/data/gamma_init.txt", header=None, sep='\t', index_col=0).T.values.reshape(6)
    n_init = pd.read_csv(f"{APP_ROOT}/data/neutron_init.txt", header=None, sep='\t', index_col=0).T.values.reshape(6)
    return n_init, g_init


def get_gset_bounds(x_init: np.ndarray, pos_delta: float = 0.5, neg_delta: float = -3.0) \
        -> Tuple[np.ndarray, np.ndarray]:
    xu = pd.read_csv(f"{APP_ROOT}/data/odvh.txt", header=None, sep='\t', index_col=0).T.values + pos_delta
    xu = xu.reshape(32)
    xl = x_init + neg_delta
    return xl, xu


def get_input_labels() -> List[str]:
    return [f"1L{z}-{c}" for z in range(22, 26) for c in range(1, 9)]


def get_output_labels() -> List[str]:
    return [f"1L{z}_{rad}" for rad in ["N", "G"] for z in range(22, 28)]


def get_objective_labels() -> List[str]:
    return ["Total Neutron", "Total Gamma", "Total Gradient Loss"]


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
