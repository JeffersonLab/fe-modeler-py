import pathlib
from typing import List

PARENT_DIR = pathlib.Path(__file__).parent.parent.as_posix()
APP_ROOT = f'{PARENT_DIR}/..'
MODEL_DIR = f'{APP_ROOT}/models'


def convert_ced_to_epics_name(name: str, is_zone: bool = False) -> str:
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
    if is_zone:
        return f"R{linac}{zone}"
    cav = name[5:6]

    return f"R{linac}{zone}{cav}"


def convert_epics_to_ced_name(name: str, is_zone: bool = False) -> str:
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
    if is_zone:
        return f"{linac}L{zone}"
    cavity = name[3]

    return f"{linac}L{zone}-{cavity}"


def get_all_zones_epicsnames(linac: int, zones: str = '23456789ABCDEFGHIJKLMNOPQ') -> List[str]:
    """Return a list of the RF EPICSNames for all zones in a linac"""
    out = []
    for z in zones:
        out.append(f"R{linac}{z}")
    return out


def get_all_cavity_epicsnames(linac: int, zones: str = '23456789ABCDEFGHIJKLMNOPQ',
                              cavities: str = '12345678') -> List[str]:
    """Return a list of the RF EPICSNames for all cavities in a linac."""

    out = []
    for z in zones:
        for c in cavities:
            out.append(f"R{linac}{z}{c}")
    return out
