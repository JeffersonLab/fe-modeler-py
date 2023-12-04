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
