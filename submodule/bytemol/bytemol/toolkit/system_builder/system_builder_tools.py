# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import json
import logging
import os
import shutil
import subprocess
import tempfile

import ase
import numpy as np
from ase.io.gromacs import write_gromacs

from bytemol.toolkit.gmxtool import topparse
from bytemol.toolkit.protein.parse_pdb import CURRENTLY_ACCEPTABLE_PROTEIN_RESIDUES
from bytemol.utils import run_command_and_check

logger = logging.getLogger(__name__)

tip3p_atp = r"""
[ atomtypes ]
;https://github.com/gromacs/gromacs/blob/main/share/top/amber99sb.ff/ffnonbonded.itp
;name  elem.num  mass  charge  ptype  sigma(nm)  epsilon(kJ/mol)
HW           1      1.008    0.0000  A   1.00000e-01  0.00000e+00
OW           8      16.00    0.0000  A   3.15061e-01  6.36386e-01
"""

opc3_atp = r"""
[ atomtypes ]
;https://github.com/gromacs/gromacs/blob/main/share/top/amber19sb.ff/ffnonbonded.itp
;name  elem.num  mass  charge  ptype  sigma(nm)  epsilon(kJ/mol)
HW_opc3  1         1.008    0.0000   A   0.000000000000   0.000000000000
OW_opc3  8          16.0    0.0000   A   0.317427035094   0.683690704000
"""

tip3p_itp = r"""
;https://github.com/gromacs/gromacs/blob/main/share/top/amber99sb.ff/tip3p.itp
[ moleculetype ]
;mol.name  nr.excl
SOL        2
[ atoms ]
;id  at.type  res.nr  res.name  at.name  cg.nr  charge    mass
1    OW       1       SOL       OW       1      -0.834    16.00000
2    HW       1       SOL       HW1      1       0.417     1.00800
3    HW       1       SOL       HW2      1       0.417     1.00800
[ settles ]
; OW   funct   doh       dhh
1      1       0.09572   0.15139
[ exclusions ]
1   2   3
2   1   3
3   1   2
"""

opc3_itp = r"""
;https://github.com/gromacs/gromacs/blob/main/share/top/amber19sb.ff/opc3.itp
[ moleculetype ]
; molname	nrexcl
SOL		2
[ atoms ]
; id  at type     res nr  res name  at name  cg nr  charge    mass
  1   OW_opc3     1       SOL       OW       1      -0.895170 16.00000
  2   HW_opc3     1       SOL       HW1      1       0.447585  1.00800
  3   HW_opc3     1       SOL       HW2      1       0.447585  1.00800
[ settles ]
; OW	funct	doh	dhh
1       1       0.09788820 0.15985070
[ exclusions ]
1	2	3
2	1	3
3	1	2
"""

# https://github.com/openmm/openmmforcefields/blob/main/openmmforcefields/ffxml/amber/tip3p_standard.xml
jctip3p_ions_atp = r"""
[ atomtypes ]
;name  elem.num  mass  charge  ptype  sigma(nm)  epsilon(kJ/mol)
  tip3pstdNa   11  22.989769  0.00  A     0.24392807     0.36584603
  tip3pstdCl   17  35.453200  0.00  A     0.4477657      0.14891274
"""

jctip3p_ions_itp = r"""
[ moleculetype ]
 NA   1
[ atoms ]
1     tip3pstdNa   1    NA     NA    1   +1.0
[ moleculetype ]
 CL   1
[ atoms ]
1     tip3pstdCl   1    CL     CL    1   -1.0
"""

# https://github.com/openmm/openmmforcefields/blob/main/openmmforcefields/ffxml/amber/ions/ionslm_126_opc3.xml
lmopt3_ions_atp = r"""
[ atomtypes ]
;name  elem.num  mass       charge  ptype  sigma(nm)    epsilon(kJ/mol)
 opc3stdNa   11  22.989769  0.00    A      0.2617460433896317      0.1260287744
 opc3stdCl   17  35.453200  0.00    A      0.4108824888063245      2.68724395648
"""

lmopt3_ions_itp = r"""
[ moleculetype ]
 NA   1
[ atoms ]
1     opc3stdNa   1    NA     NA    1   +1.0
[ moleculetype ]
 CL   1
[ atoms ]
1     opc3stdCl   1    CL     CL    1   -1.0
"""


class GMXError(Exception):
    """Exception raised when a GROMACS command fails."""


def gmx_process(arguments: str, user_input: str = ""):
    """Execute a GROMACS command via subprocess.

    Args:
        arguments: GROMACS command-line arguments (e.g., ``"solvate -cp in.gro -o out.gro"``).
        user_input: Optional shell prefix prepended to the command
            (e.g., ``"echo SOL |"`` to pipe input to gmx).

    Raises:
        GMXError: If the GROMACS process returns a non-zero exit code.
    """
    assert isinstance(arguments, str) and arguments
    my_env = os.environ.copy()
    gmx_path = my_env.pop('GMX_PATH', 'gmx')

    try:
        run_command_and_check(" ".join([user_input, gmx_path, arguments]),
                              env={
                                  'GMX_NO_QUOTES': '1',
                                  'GMX_MAXBACKUP': '-1'
                              })
    except subprocess.CalledProcessError as exc:
        logger.exception('%s', exc)
        raise GMXError("GMX process failed") from exc

    return


def create_gas_gro(atoms: ase.Atoms, gro_file: str, resname: str):
    """Write an ASE Atoms object to a GROMACS gro file for a gas-phase molecule.

    Sets a 20 Å cubic box with PBC and applies the same residue name to
    all atoms.

    Args:
        atoms: ASE Atoms object with atomic positions.
        gro_file: Output path for the gro file.
        resname: Residue name applied to every atom (max 5 characters).
    """
    atoms.set_pbc([True] * 3)
    atoms.set_cell([20] * 3)
    atoms.set_array('residuenames', np.asarray([resname] * atoms.positions.shape[0]))
    write_gromacs(gro_file, atoms)


def mod_itp_moleculename_inplace(itp_file: str, new_molecule_name: str):
    """Rename the moleculetype entry in an itp file in place.

    Modifies the first non-comment line after ``[ moleculetype ]`` to use
    *new_molecule_name*.

    Args:
        itp_file: Path to the itp file to modify.
        new_molecule_name: New moleculetype name.
    """
    with open(itp_file, 'r') as f_in:
        lines = f_in.readlines()

    reading_moleculetype = False

    for i, line in enumerate(lines):
        if line.strip().startswith('[ moleculetype ]'):
            reading_moleculetype = True
        elif reading_moleculetype:
            parts = line.split()
            if parts and parts[0][0] != ';':
                parts[0] = new_molecule_name
                lines[i] = '              '.join(parts) + '\n'
                break

    with open(itp_file, 'w') as f_out:
        f_out.writelines(lines)


def mod_itp_resname_inplace(itp_file: str, new_resname: str):
    """Rename all residue names in an itp file in place.

    Args:
        itp_file: Path to the itp file to modify.
        new_resname: New residue name (max 5 characters).

    Raises:
        AssertionError: If *new_resname* exceeds 5 characters or the itp contains
            more than one moleculetype.
    """
    assert len(new_resname) <= 5
    tfs = topparse.TopoFullSystem.from_file(itp_file)
    assert len(tfs.mol_topos) == 1
    topmol = tfs.mol_topos[0]
    for atom in topmol.atoms:
        atom.residue = new_resname
    with open(itp_file, 'w') as f:
        f.write(tfs.str_mol_itp(0))


def mod_itp_atomtype_inplace(itp_file: str, new_atomtype_prefix: str):
    """Prefix all atomtype names in an itp file in place.

    Updates both the ``[ atoms ]`` section and the ``[ atomtypes ]`` section,
    adding ``{prefix}_`` before each atomtype name to avoid naming clashes
    between different molecules.

    Args:
        itp_file: Path to the itp file to modify.
        new_atomtype_prefix: Prefix string prepended to each atomtype (e.g., ``"M00"``).

    Raises:
        AssertionError: If the itp contains more than one moleculetype.
    """
    print(f"\nmod itp file {itp_file} atomtype prefix to {new_atomtype_prefix}\n")
    tfs = topparse.TopoFullSystem.from_file(itp_file)
    assert len(tfs.mol_topos) == 1
    # update atomtypes in itp file [atoms] section
    topmol = tfs.mol_topos[0]
    for atom in topmol.atoms:
        atom.atype = new_atomtype_prefix + "_" + atom.atype
    # update atomtypes in itp file [atomtypes] section
    top_atypes = topparse.TopoAtomTypes(tfs.uuid)
    prev_atyps_copy = top_atypes.type_to_index.copy()
    for atomtype in prev_atyps_copy:
        top_atypes.rename_atomtype(atomtype, new_atomtype_prefix + "_" + atomtype)
    with open(itp_file, 'w') as f:
        f.write(tfs.str_mol_itp(0))


def get_prot_cofactor_molnames(top: str) -> tuple[list[str], list[str]]:
    """Extract protein and cofactor moleculetype names from a topology file.

    Classifies each molecule as protein or cofactor based on whether its first
    atom's residue is in ``CURRENTLY_ACCEPTABLE_PROTEIN_RESIDUES``.

    Args:
        top: Path to a GROMACS topology file (.top).

    Returns:
        A tuple ``(protein_molnames, cofactor_molnames)`` where each element is
        a list of unique moleculetype names.
    """
    tfs = topparse.TopoFullSystem.from_file(top)
    protein_molnames = []
    cofactor_molnames = []
    for i, mol in enumerate(tfs.molecules):
        moltop_index = tfs.mol_to_topo_index[i]
        moltop = tfs.mol_topos[moltop_index]
        first_atom = moltop.atoms[0]
        if first_atom.residue in CURRENTLY_ACCEPTABLE_PROTEIN_RESIDUES:
            # current molecule is protein
            if mol.name not in protein_molnames:
                protein_molnames.append(mol.name)
        else:
            if mol.name not in cofactor_molnames:
                cofactor_molnames.append(mol.name)
    return (protein_molnames, cofactor_molnames)


def get_ligand_cofactor_molnames(itps: list[str],
                                 ligand_or_cofactor_identities: list[str] = None) -> tuple[list[str], list[str]]:
    """Extract ligand and cofactor moleculetype names from itp files.

    Args:
        itps: Paths to itp files.  Each file must contain exactly one moleculetype.
        ligand_or_cofactor_identities: Identity labels (``"LIG"`` or ``"COF"``)
            for each itp file.  If ``None``, all molecules are treated as ligands.

    Returns:
        A tuple ``(ligand_molnames, cofactor_molnames)`` where each element is
        a list of unique moleculetype names.

    Raises:
        AssertionError: If any itp file contains more than one moleculetype.
    """
    ligand_molnames = []
    cofactor_molnames = []
    if ligand_or_cofactor_identities is None:
        ligand_or_cofactor_identities = len(itps) * ["LIG"]
    for itp, lig_or_cof in zip(itps, ligand_or_cofactor_identities):
        tfs = topparse.TopoFullSystem.from_file(itp)
        assert len(tfs.molecules) == 1
        mol = tfs.molecules[0]
        if lig_or_cof == "LIG":
            if mol.name not in ligand_molnames:
                ligand_molnames.append(mol.name)
        else:
            if mol.name not in cofactor_molnames:
                cofactor_molnames.append(mol.name)
    return (ligand_molnames, cofactor_molnames)


def get_index_summary_file(top_path: str, out_json: str, molnames: dict[str, list[str]]):
    """Generate a JSON file mapping molecule categories to 0-based atom ID lists.

    Produces a JSON file with atom ID groupings for protein, protein backbone,
    protein heavy atoms, cofactors, ligands, and other molecules.

    Args:
        top_path: Path to the system topology file (.top).
        out_json: Output path for the JSON index file.
        molnames: Dictionary with keys ``"protein"``, ``"cofactors"``, ``"ligands"``
            mapping to lists of moleculetype names.  A moleculetype must not appear
            in more than one category (duplicates within the same category are allowed).

    Raises:
        IOError: If a moleculetype appears in more than one category, or if an
            atom mass is below 1.00 amu.
    """
    # input sanity check:
    molecule_types = set()
    for category in ["protein", "cofactors", "ligands"]:
        for moleculetype in molnames[category]:
            if moleculetype not in molecule_types:
                molecule_types.add(moleculetype)
            else:
                raise IOError(
                    f"duplicate molecule type {moleculetype} not allowed to share between protein, cofactors and ligands three different collections"
                )

    tfs = topparse.TopoFullSystem.from_file(top_path)
    summary_info = {
        "protein": {},
        "protein_backbone": {},
        "protein_heavy": {},
        "cofactors": {},
        "ligands": {},
        "others": {}
    }

    # write all atoms sections
    next_aid = 0
    for i, mol in enumerate(tfs.molecules):
        category = next((key for key, names in molnames.items() if mol.name in names), "others")

        if mol.name not in summary_info[category]:
            summary_info[category][mol.name] = []

        aid_lists = summary_info[category][mol.name]
        moltop_index = tfs.mol_to_topo_index[i]
        moltop = tfs.mol_topos[moltop_index]
        for _ in range(mol.nr):
            assert aid_lists is not None
            cur_molecule_aids = list(range(next_aid, next_aid + moltop.natoms))
            aid_lists.append(cur_molecule_aids)
            next_aid = next_aid + moltop.natoms

    # write protein_backbone and protein_heavyatoms
    next_aid = 0
    for i, mol in enumerate(tfs.molecules):
        if mol.name in molnames["protein"]:
            if mol.name not in summary_info["protein_backbone"]:
                summary_info["protein_backbone"][mol.name] = []
                summary_info["protein_heavy"][mol.name] = []

            prot_bb_lists = summary_info["protein_backbone"][mol.name]
            prot_heavy_lists = summary_info["protein_heavy"][mol.name]

        else:
            prot_bb_lists = None
            prot_heavy_lists = None

        moltop_index = tfs.mol_to_topo_index[i]
        moltop = tfs.mol_topos[moltop_index]
        for _ in range(mol.nr):
            cur_bb = []
            cur_heavy = []
            if prot_bb_lists is not None:
                for atom in moltop.atoms:
                    if atom.atom in ['CA', 'C', 'N']:
                        cur_bb.append(next_aid + atom.nr - 1)  # atom.nr is 1-based
                    if float(atom.mass) > 1.01:
                        cur_heavy.append(next_aid + atom.nr - 1)
                    elif float(atom.mass) < 1.00:
                        raise IOError("found atom mass < 1.00 amu, this is wierd, check input")

                prot_bb_lists.append(cur_bb)
                prot_heavy_lists.append(cur_heavy)

            next_aid = next_aid + moltop.natoms

    json_dir = os.path.dirname(os.path.abspath(out_json))
    os.makedirs(json_dir, exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(summary_info, f, indent=4)


def read_gro_file(gro_path: str) -> tuple[str, int, list[str], str]:
    """Parse a GROMACS gro file into its components.

    Args:
        gro_path: Path to the gro file.

    Returns:
        A tuple ``(title, atom_count, atom_lines, box_dimension)`` where
        *atom_count* is an int, *atom_lines* is a list of strings (one per
        atom), and the other elements are strings.
    """

    with open(gro_path, 'r') as f_in:
        lines = f_in.readlines()
    title = lines[0]
    atom_count = int(lines[1].strip())
    atom_lines = lines[2:-1]
    box_dimension = lines[-1]

    return title, atom_count, atom_lines, box_dimension


def combine_gro_lst(gros: list[str], combined_gro: str):
    """Concatenate multiple gro files into one.

    Combines atom entries from all input gro files, re-indexes atom serial
    numbers, and uses the box dimensions from the first gro file without
    recalculation.

    Args:
        gros: List of paths to gro files to combine.  Must contain at least one file.
        combined_gro: Output path for the combined gro file.

    Raises:
        AssertionError: If *gros* is empty.
    """
    assert gros and len(gros) >= 1
    if len(gros) == 1:
        shutil.copy(gros[0], combined_gro)
        return

    orig_gro = gros[0]
    orig_title, orig_atom_count, orig_lines, orig_box = read_gro_file(orig_gro)
    combined_atom_count = orig_atom_count
    combined_lines = orig_lines

    if len(gros) > 1:
        additional_gros = gros[1:]
        for additional_gro in additional_gros:
            _, new_atom_count, new_lines, _ = read_gro_file(additional_gro)
            combined_atom_count += new_atom_count

            #re-index the atoms in the additional gro file
            for i, _ in enumerate(new_lines):
                new_atom_index = int(i + orig_atom_count + 1)
                new_lines[i] = new_lines[i][:15] + f'{new_atom_index:>5d}' + new_lines[i][20:]

            combined_lines += new_lines

    # Use the box dimension in the orginal gro file
    combined_box_dimension = orig_box

    with open(combined_gro, 'w') as f_out:
        f_out.write(orig_title)
        f_out.write(f'{combined_atom_count}\n')
        f_out.writelines(combined_lines)
        f_out.write(combined_box_dimension)


def format_combined_gro(gro: str, top: str):
    """Fix residue IDs and names in a combined gro file based on topology.

    After :func:`combine_gro_lst`, residue IDs may be inconsistent and residue
    names may not match the topology.  This function rewrites the gro file in
    place, correcting residue numbering and updating residue names from the
    topology.

    Args:
        gro: Path to the combined gro file (modified in place).
        top: Path to the corresponding topology file (.top).

    Raises:
        AssertionError: If either file does not exist.
    """
    assert os.path.exists(gro)
    assert os.path.exists(top)
    tfs = topparse.TopoFullSystem.from_file(top)

    # step 1. get residue natom list for all residue instance inside gro
    # record resname for each atom in top
    resname_atom_list = []
    residue_natom_list = []
    for i, mol in enumerate(tfs.molecules):
        resname_atom_list_in_mol = []
        residue_natom_list_in_mol = []
        moltop_index = tfs.mol_to_topo_index[i]
        moltop = tfs.mol_topos[moltop_index]
        cur_residue_natom = 0
        for aid, atom in enumerate(moltop.atoms):
            cur_residue_natom += 1
            resname_atom_list_in_mol.append(atom.residue)
            if aid == len(moltop.atoms) - 1 or atom.resnr != moltop.atoms[aid + 1].resnr:
                residue_natom_list_in_mol.append(cur_residue_natom)
                cur_residue_natom = 0
        for _ in range(mol.nr):
            residue_natom_list.extend(residue_natom_list_in_mol)
            resname_atom_list.extend(resname_atom_list_in_mol)

    # step 2. get atom index list (0-based) where these atoms are always the first atom inside the residue
    new_residue_first_atom_index = []
    accu_count = 0
    for natom in residue_natom_list:
        new_residue_first_atom_index.append(accu_count)
        accu_count += natom

    # step 3. rewrite residue id
    with open(gro, 'r') as f_in:
        lines = f_in.readlines()

    updated_lines = lines[:2]  # header and natom
    atom_lines = lines[2:-1]
    residue_index = 0  # index of new_residue_first_atom_index
    residue_id = "    1"
    for i, (atom_line, updated_resname) in enumerate(zip(atom_lines, resname_atom_list)):
        if residue_index < len(new_residue_first_atom_index) and i == new_residue_first_atom_index[residue_index]:
            residue_id = residue_index + 1
            residue_id = f"{residue_id:>5}"
            residue_id = residue_id[:5]
            residue_index += 1
        updated_resname = f"{updated_resname:<5}"
        updated_resname = updated_resname[:5]
        updated_atom_line = residue_id + updated_resname + atom_line[10:]
        updated_lines.append(updated_atom_line)

    updated_lines.append(lines[-1])  # box dimension

    with open(gro, 'w') as f_out:
        f_out.writelines(updated_lines)


def _from_itp_to_atpitp_files(itp_list: list[str]):
    """Convert itp files to separated itp + atp file pairs.

    For each input itp file, writes a temporary file pair where the atomtypes
    section is separated into a standalone .atp file.

    Args:
        itp_list: List of paths to itp files.

    Returns:
        A tuple ``(atp_files, itp_files)`` of temporary file paths.
    """
    out_atps = []
    out_itps = []
    tmpdirname = tempfile.mkdtemp()
    for itp_file in itp_list:
        assert os.path.exists(itp_file)
        itp_fname = os.path.basename(itp_file)
        out_file = os.path.join(tmpdirname, f"tmp_{itp_fname}")
        ligtfs = topparse.TopoFullSystem.from_file(itp_file)
        ligtfs.write_itp(out_file, separated_atp=True)
        out_atps.append(out_file[:-4] + ".atp")
        out_itps.append(out_file)
    return (out_atps, out_itps)


def _merge_atp_sections(topo_files: list[str]):
    """Merge ``[ atomtypes ]`` sections from multiple topology files.

    Collects all atomtype records across the given files.  Duplicate atomtype
    names with identical parameters are allowed; duplicates with different
    parameters raise an error.

    Args:
        topo_files: List of paths to topology files (.top or .itp).

    Returns:
        A list of strings representing the merged ``[ atomtypes ]`` section.

    Raises:
        IOError: If the same atomtype name has different parameters in different
            files.
    """
    all_atomtype_records = dict()  # atomtype: atomtype line
    for p in topo_files:
        tfs = topparse.TopoFullSystem.from_file(p)
        ta = topparse.TopoAtomTypes(tfs.uuid)
        for record in ta.atomtypes:
            if record.name in all_atomtype_records.keys():
                newstr = str(record)
                oldstr = all_atomtype_records[record.name]
                if newstr != oldstr:
                    raise IOError(
                        f"same atom type name {record.name} in topo files {topo_files} have different params.")
            else:
                all_atomtype_records[record.name] = str(record)

    lines = [
        "[ atomtypes ]",
    ]
    for _, v in all_atomtype_records.items():
        lines.append(v)
    return lines


def _merge_itp_sections(itp_files_from_toparse: list[str]):
    """Concatenate itp file contents (excluding atomtypes sections).

    Args:
        itp_files_from_toparse: List of paths to itp files that have already been
            separated from their atomtypes sections.

    Returns:
        A list of stripped lines from all itp files.

    Raises:
        AssertionError: If any itp file still contains an ``[ atomtypes ]`` section.
    """
    lines = []
    for itp in itp_files_from_toparse:
        with open(itp, 'r') as f:
            for line in f:
                assert "atomtypes" not in lines, f"itp section should not be included in {itp} file"
                lines.append(line.strip())
    return lines


def _moltype_count_itp_files(itp_files):
    """Generate ``[ molecules ]`` section lines from a list of itp files.

    Consecutive duplicate itp paths are merged into a single entry with an
    incremented count.

    Args:
        itp_files: List of itp file paths.  Duplicates must be consecutive.

    Returns:
        A list of strings in the format ``"MolName    count"``, or ``None`` if
        *itp_files* is empty.
    """
    if not itp_files:
        return

    lines = []
    count = 0
    for i, _itp in enumerate(itp_files):
        # Check if it is the same as the next ITP (to handle consecutive duplicates)
        if i < len(itp_files) - 1 and _itp == itp_files[i + 1]:
            count += 1
            continue

        count += 1
        tfs = topparse.TopoFullSystem.from_file(_itp)
        topo_index = tfs.mol_to_topo_index[0]
        assert tfs.molecules[0].name == tfs.mol_topos[topo_index].moleculetype.name
        lines.append(f"{tfs.molecules[0].name}    {count}")
        count = 0

    return lines


def create_combined_top(output_top: str,
                        prot_top: str = None,
                        itp_list: list[str] = None,
                        itp_identities: list[str] = None,
                        keep_tmp_files: bool = False):
    """Combine protein and small-molecule topologies into a single system topology.

    Merges the topology from a protein .top file and a list of small-molecule
    .itp files.  The ``[ molecules ]`` section follows the order: ligands,
    protein molecules, then cofactors.

    Args:
        output_top: Output path for the combined topology file (.top).
        prot_top: Path to the protein topology file.  Optional if *itp_list* is
            provided.
        itp_list: List of paths to small-molecule itp files.  Optional if
            *prot_top* is provided.
        itp_identities: Identity labels (``"LIG"`` or ``"COF"``) for each itp
            in *itp_list*.  Defaults to all ``"LIG"`` if not specified.
        keep_tmp_files: If ``True``, intermediate temporary files are preserved.

    Raises:
        AssertionError: If both *prot_top* and *itp_list* are empty, or if
            *itp_identities* length does not match *itp_list*.
    """

    # input sanity check
    assert output_top.endswith(".top")
    if itp_list is not None:
        if itp_identities is None:
            itp_identities = ["LIG"] * len(itp_list)
        assert len(itp_list) == len(
            itp_identities), f"len(itp_list) {len(itp_list)} != len(itp_identities) {len(itp_identities)}"
    else:
        assert itp_identities is None

    assert all([id in ["COF", "LIG"] for id in itp_identities
               ]), f"itp_identities should be either COF or LIG, got {itp_identities}"
    assert prot_top is not None or itp_list, "prot_top and itp_list can not be empty at the same time"

    # easy case
    if not itp_list:
        shutil.copy(prot_top, output_top)
        return

    tmp_file_list = []
    # data parsing
    topo_list = []  # .top and .itp topology files
    _itps = []  # topparse parsed itp section files for _merge_itp_sections
    tmpdirname = tempfile.mkdtemp()
    if prot_top is not None:
        assert os.path.exists(prot_top)
        topo_list.append(prot_top)

        protfs = topparse.TopoFullSystem.from_file(prot_top)
        prot_itps = []
        for i in range(len(protfs.molecules)):
            _, proitp = protfs.str_mol_atp_itp(i)
            proitp_file = os.path.join(tmpdirname, f"tmp_prot_{i}.itp")
            with open(proitp_file, "w") as f:
                f.write(proitp)
            prot_itps.append(proitp_file)
            tmp_file_list.append(proitp_file)

        prot_itps = list(dict.fromkeys(prot_itps))
        _itps.extend(prot_itps)

    if itp_list is not None:
        _itp_list = list(dict.fromkeys(itp_list))
        topo_list.extend(_itp_list)
        _, lig_itps = _from_itp_to_atpitp_files(_itp_list)
        _itps.extend(lig_itps)
        tmp_file_list.extend(lig_itps)
        tmp_file_list.extend([_itp[:-4] + ".atp" for _itp in lig_itps])

    # now generating topology file for this combined system
    lines = []
    lines.append(str(topparse.TopoDefaults()))

    # write atp section to top file
    atp_section = _merge_atp_sections(topo_list)
    lines.extend(atp_section)

    # write itp section to top file
    itp_section = _merge_itp_sections(_itps)
    lines.extend(itp_section)

    # now write system info
    lines.append("[ system ]")
    lines.append("system")
    lines.append("[ molecules ]")

    # write ligand top included molecule types
    lig_itps = [_itp for i, _itp in enumerate(itp_list) if itp_identities[i] == "LIG"]
    cof_itps = [_itp for i, _itp in enumerate(itp_list) if itp_identities[i] == "COF"]
    if len(lig_itps) > 0:
        _section_lines = _moltype_count_itp_files(lig_itps)
        lines.extend(_section_lines)

    # write protein top included molecule types
    if prot_top is not None:
        for i in range(len(protfs.molecules)):
            topo_index = protfs.mol_to_topo_index[i]
            assert protfs.molecules[i].name == protfs.mol_topos[topo_index].moleculetype.name
            lines.append(f"{protfs.molecules[i].name}    {protfs.molecules[i].nr}")

    # write cofactor top included molecule types
    if len(cof_itps) > 0:
        _section_lines = _moltype_count_itp_files(cof_itps)
        lines.extend(_section_lines)

    save_dir = os.path.dirname(os.path.abspath(output_top))
    os.makedirs(save_dir, exist_ok=True)
    with open(output_top, "w") as fw:
        for line in lines:
            fw.write(line + "\n")

    # to make better top format
    tfs = topparse.TopoFullSystem.from_file(output_top)
    tfs.write_top(output_top)

    if not keep_tmp_files:
        tmp_file_list = set(tmp_file_list)
        for f in tmp_file_list:
            os.remove(f)
        for f in tmp_file_list:
            p = os.path.dirname(f)
            if os.path.exists(p):
                shutil.rmtree(p)

    return

# gromacs/share/gromacs/top/residuetypes.dat
GMX_BUILT_IN_SOLVENT_RESNAMES = ["SOL", "WAT", "HOH", "OHH", "TIP", "T3P", "T4P", "T5P", "T3H"]


def include_water_in_top(top_path: str,
                         num: int,
                         output_top: str,
                         water_model: str = "tip3p",
                         keep_tmp_files: bool = False):
    """
    Add water molecules and ion definitions to a system topology.

    The input topology must not already contain solvent molecules (checked by
    moleculetype name ``"SOL"`` and residue types in ``GMX_BUILT_IN_SOLVENT_RESNAMES``).

    Args:
        top_path: Path to the input topology file (.top) without water.
        num: Number of water molecules to add.  Must be a positive integer.
        output_top: Output path for the topology with water included.
        water_model: Water model to use — ``"tip3p"`` or ``"opc3"``.
        keep_tmp_files: If ``True``, intermediate temporary files are preserved.

    Raises:
        AssertionError: If *num* is not a positive integer, the input topology
            already contains solvent moleculetypes/residues.
        RuntimeError: If *water_model* is not ``"tip3p"`` or ``"opc3"``.
    """
    assert isinstance(num, int) and num > 0

    water_atp, water_itp = None, None
    ions_atp, ions_itp = None, None

    if water_model.lower() == "tip3p":
        water_atp, water_itp = tip3p_atp, tip3p_itp
        ions_atp, ions_itp = jctip3p_ions_atp, jctip3p_ions_itp
    elif water_model.lower() == "opc3":
        water_atp, water_itp = opc3_atp, opc3_itp
        ions_atp, ions_itp = lmopt3_ions_atp, lmopt3_ions_itp
    else:
        raise RuntimeError(f"water_model {water_model} must be tip3p or opc3")

    lines = []

    # write atp to top file
    tfs = topparse.TopoFullSystem.from_file(top_path)
    lines.append(str(topparse.TopoDefaults(tfs.uuid)))

    tmpdirname = tempfile.mkdtemp()
    tmp_files = []

    tmp_water = os.path.join(tmpdirname, "water.itp")
    with open(tmp_water, "w") as f:
        f.writelines(water_atp + '\n')
        f.writelines(water_itp)
    tmp_files.append(tmp_water)

    tmp_ion = os.path.join(tmpdirname, "ions.itp")
    with open(tmp_ion, "w") as f:
        f.writelines(ions_atp + '\n')
        f.writelines(ions_itp)
    tmp_files.append(tmp_ion)

    topo_list = [top_path, tmp_water, tmp_ion]
    atp_section = _merge_atp_sections(topo_list)
    if not keep_tmp_files:
        shutil.rmtree(tmpdirname)
    lines.extend(atp_section)

    # write itp to top file
    for i in range(len(tfs.molecules)):
        _, _itp = tfs.str_mol_atp_itp(i)
        lines.append(_itp)

    # include tip3p itp
    lines.append(water_itp)

    # include ions itp
    lines.append(ions_itp)

    # now write system info
    lines.append("[ system ]")
    lines.append("system")
    lines.append("[ molecules ]")
    shouldnt_contain_restype = set(GMX_BUILT_IN_SOLVENT_RESNAMES)
    for i in range(len(tfs.molecules)):
        topo_index = tfs.mol_to_topo_index[i]
        molecule_type = tfs.molecules[i].name
        assert molecule_type == tfs.mol_topos[topo_index].moleculetype.name
        assert molecule_type != "SOL", "crystal water should not share 'SOL' molecule type with solvent"
        all_restypes = set([atom.residue for atom in tfs.mol_topos[topo_index].atoms])
        shouldnt_contain = all_restypes.intersection(shouldnt_contain_restype)
        assert len(
            shouldnt_contain
        ) == 0, f"residue types in moleculetype {molecule_type}: crystal water should not contain solvent restypes {shouldnt_contain}"
        lines.append(f"{molecule_type}    {tfs.molecules[i].nr}")

    lines.append(f"SOL    {num}")

    save_dir = os.path.dirname(os.path.abspath(output_top))
    os.makedirs(save_dir, exist_ok=True)
    with open(output_top, "w") as fw:
        for line in lines:
            fw.write(line + "\n")

    # to make better top format
    tfs = topparse.TopoFullSystem.from_file(output_top)
    tfs.write_top(output_top)

    return


def get_system_charge(top_file: str) -> float:
    """Calculate the total net charge of the system from a topology file.

    Args:
        top_file: Path to a GROMACS topology file (.top).

    Returns:
        Total system charge as a float.
    """
    tfs = topparse.TopoFullSystem.from_file(top_file)
    system_charge = 0.
    for i, molecule in enumerate(tfs.molecules):
        topo_index = tfs.mol_to_topo_index[i]
        molecule_topo = tfs.mol_topos[topo_index]
        molecule_charge = sum(molecule_topo.get_charges())
        system_charge += molecule.nr * molecule_charge
    return system_charge


def get_num_alchemwat(charge_needed: float, charge_range_per_alchem_water: tuple[float, float] = (-0.4, 0.6)) -> int:
    """Calculate the number of alchemical water molecules needed for charge neutralization.

    Each alchemical water can offset a charge within *charge_range_per_alchem_water*.
    For positive *charge_needed* the upper bound is used; for negative, the lower bound.

    Args:
        charge_needed: Total charge to be balanced (in electron units).
        charge_range_per_alchem_water: Per-molecule charge offset range
            ``(lower, upper)``.  Defaults to ``(-0.4, 0.6)``.

    Returns:
        Minimum number of alchemical water molecules required.
    """
    # one alchemical water molecule can help balance the charge ranges from [-0.4, 0.6]
    if charge_needed <= 0:
        idx = 0
    else:
        idx = 1
    charge_max_per_mol = charge_range_per_alchem_water[idx]
    num_alchem_water = charge_needed // charge_max_per_mol if np.isclose(
        charge_needed % charge_max_per_mol, 0.) else (charge_needed // charge_max_per_mol) + 1
    return int(num_alchem_water)
