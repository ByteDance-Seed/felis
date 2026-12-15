# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import pytest

from felis.utils.topfile_tools import (
    check_water_model_compatibility,
    get_top_system_bonds_1direct,
    get_top_system_symbols,
)


@pytest.fixture(scope="module", name="water_top_file")
def _water_top_file(tmp_path_factory) -> str:
    """Create a minimal GROMACS .top for a replicated water (H-O-H) system."""

    top_text = """
[ defaults ]
1           2            yes          0.5        0.8333

[ atomtypes ]
OW       8       15.9994   0.0     A       3.15075e-01 6.36386e-01
HW       H       1.0080    0.0     A       0.00000e+00 0.00000e+00

[ moleculetype ]
Water   2

[ atoms ]
1     HW    1      H-O-H    H1    1     0.417
2     OW    1      H-O-H    O     1    -0.834     15.9994
3     HW    1      H-O-H    H2    1     0.417

[ bonds ]
1     2   1       0.10    1000
2     3   1       0.10    1000

[ system ]
Water box

[ molecules ]
Water      2
"""
    out_dir = tmp_path_factory.mktemp("top")
    top_path = out_dir / "water_h-o-h.top"
    top_path.write_text(top_text)
    return str(top_path)


def test_get_top_system_symbols_water_h_o_h(water_top_file: str):
    symbols = get_top_system_symbols(water_top_file)
    assert symbols == ["H", "O", "H"] * 2


def test_get_top_system_bonds_base0_replicated_water(water_top_file: str):
    bonds = get_top_system_bonds_1direct(water_top_file, base=0)
    assert bonds == [(0, 1), (1, 2), (3, 4), (4, 5)]


def test_get_top_system_bonds_base1_replicated_water(water_top_file: str):
    bonds = get_top_system_bonds_1direct(water_top_file, base=1)
    assert bonds == [(1, 2), (2, 3), (4, 5), (5, 6)]


def test_get_top_system_bonds_rejects_invalid_base(water_top_file: str):
    with pytest.raises(ValueError, match=r"base must be 0 or 1"):
        get_top_system_bonds_1direct(water_top_file, base=2)


@pytest.fixture(name="water_model_top_files")
def _water_model_top_files(tmp_path) -> dict[str, str]:
    signatures = {
        "tip3p": {
            "charges": (-0.834, 0.417),
            "oxygen_vw": (0.315061, 0.636386),
            "settle": (0.09572, 0.15139),
        },
        "opc3": {
            "charges": (-0.895170, 0.447585),
            "oxygen_vw": (0.317427035094, 0.683690704),
            "settle": (0.09788820, 0.15985070),
        },
    }
    top_files = {}
    for model, signature in signatures.items():
        oxygen_charge, hydrogen_charge = signature["charges"]
        sigma, epsilon = signature["oxygen_vw"]
        doh, dhh = signature["settle"]
        top_file = tmp_path / f"{model}.top"
        top_file.write_text(f"""
[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
OW 8 16.0 0.0 A {sigma} {epsilon}
HW 1 1.008 0.0 A 0.1 0.0

[ moleculetype ]
CRW 2

[ atoms ]
1 OW 1 CRW OW 1 {oxygen_charge} 16.0
2 HW 1 CRW HW1 1 {hydrogen_charge} 1.008
3 HW 1 CRW HW2 1 {hydrogen_charge} 1.008

[ settles ]
1 1 {doh} {dhh}

[ system ]
Crystal water

[ molecules ]
CRW 2
""")
        top_files[model] = str(top_file)
    return top_files


@pytest.mark.parametrize(
    ("existing_model", "bulk_water_model"),
    [
        ("tip3p", "opc3"),
        ("opc3", "tip3p"),
    ],
)
def test_check_water_model_compatibility_rejects_mismatch(water_model_top_files, existing_model, bulk_water_model):
    with pytest.raises(
            ValueError,
            match=rf"molecule type 'CRW' contains 2 {existing_model.upper()} water molecule.*"
            rf"configured bulk water model is {bulk_water_model.upper()}"):
        check_water_model_compatibility([water_model_top_files[existing_model]], bulk_water_model)


@pytest.mark.parametrize("water_model", ["tip3p", "opc3"])
def test_check_water_model_compatibility_accepts_match(water_model_top_files, water_model):
    check_water_model_compatibility([water_model_top_files[water_model]], water_model)


def test_check_water_model_compatibility_ignores_missing_topology():
    check_water_model_compatibility([None], "tip3p")
