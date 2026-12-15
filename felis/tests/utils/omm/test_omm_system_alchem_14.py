# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Real Reference-platform checks for independent alchemical 1-4 forces."""

from itertools import permutations
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from openmm import Context
from openmm import CustomExternalForce
from openmm import CustomTorsionForce
from openmm import NonbondedForce
from openmm import PeriodicTorsionForce
from openmm import Platform
from openmm import System
from openmm import unit
from openmm import VerletIntegrator
from openmm import XmlSerializer
from openmm.app import GromacsTopFile
import pytest

from bytemol.core import Molecule
from bytemol.core import MoleculeGraph
from felis.configs import GlobalKeys
from felis.utils.omm import omm_system


@pytest.fixture(name="plugin_instances")
def fixture_plugin_instances(monkeypatch):
    """Replace only the plugin API, never the custom-force energy evaluation."""
    instances = []

    class FakePerturbNonbondedForce(CustomExternalForce):
        PME = 1
        OMM = 0
        CuPO = 1

        def __init__(self):
            super().__init__("0")
            self.setName("PerturbNonbondedForce")
            self.particles = []
            self.exceptions = []
            self.settings = {}
            self.schedules = ()
            instances.append(self)

        def addParticle(self, *parameters):
            self.particles.append(parameters)
            return len(self.particles) - 1

        def getParticleParameters(self, index):
            return self.particles[index]

        def addException(self, *parameters):
            self.exceptions.append(parameters)
            return len(self.exceptions) - 1

        def setSoftcoreAlpha(self, value):
            self.settings["alpha"] = value

        def setNonbondedMethod(self, method):
            self.settings["method"] = method

        def setCutoffDistance(self, distance):
            self.settings["cutoff"] = distance

        def setEwaldErrorTolerance(self, tol):
            self.settings["ewald_error_tolerance"] = tol

        def setBackend(self, backend):
            self.settings["backend"] = backend

        def setUseDispersionCorrection(self, enabled):
            self.settings["dispersion_correction"] = enabled

        def setExceptionsUsePeriodicBoundaryConditions(self, enabled):
            self.settings["exceptions_pbc"] = enabled

        def enableEnergyConstantCache(self, enabled):
            self.settings["cache"] = enabled

        def setLambdaSchedules(self, *schedules):
            self.schedules = schedules

    monkeypatch.setitem(
        sys.modules,
        "PerturbNonbondedPlugin",
        SimpleNamespace(PerturbNonbondedForce=FakePerturbNonbondedForce),
    )
    return instances


def _schedules():
    return {
        "lambdaA_charge": [1.0, 0.5, 0.25, 0.0],
        "lambdaB_charge": [0.0, 0.5, 0.75, 1.0],
        "lambdaC_charge": [0.0, 0.0, 0.0, 0.0],
        "lambdaA_vdw": [1.0, 1.0, 0.5, 0.0],
        "lambdaB_vdw": [0.0, 0.0, 0.5, 1.0],
        "torsionLambda": [1.0, 0.75, 0.5, 1.0 / 3.0],
        "rest2_scale": [1.0, 1.0, 1.0, 1.0],
    }


def _torsion_system(monkeypatch, smiles="CCCCC", offset=0, add_propers=True):
    molecule = Molecule.from_smiles(smiles)
    graph = MoleculeGraph(molecule)
    system = System()
    for _ in range(offset + molecule.natoms):
        system.addParticle(12.0)
    torsion = PeriodicTorsionForce()
    if add_propers:
        for index, proper in enumerate(graph.get_propers()):
            atoms = [atom + offset for atom in proper]
            # Every Fourier term, including hydrogen-containing alternatives,
            # must move together when its central bond is selected.
            torsion.addTorsion(*atoms, 1, 0.2, (index + 1) * 0.01)
            torsion.addTorsion(*atoms, 3, 0.4, (index + 1) * 0.02)
    system.addForce(torsion)
    gk = GlobalKeys()
    gk.ab.ligatoms = list(range(offset, offset + molecule.natoms))
    gk.filename.monomer = "unused.sdf"
    monkeypatch.setattr(omm_system, "Molecule", lambda _filename: molecule)
    return system, gk, graph, torsion


def _expected_hot_atoms(graph, offset=0):
    """Independent graph-neighborhood definition, not representative quartets."""
    linear_centers = {frozenset(proper[1:3]) for proper in graph.get_linear_propers()}
    hot = set()
    for _, p2, p3, _ in graph.get_tfd_propers():
        if frozenset((p2, p3)) not in linear_centers:
            hot.update((p2, p3))
            hot.update(graph.get_neighbor_ids(p2))
            hot.update(graph.get_neighbor_ids(p3))
    return {atom + offset for atom in hot}


def _global_parameters(force):
    return {
        force.getGlobalParameterName(index): force.getGlobalParameterDefaultValue(index)
        for index in range(force.getNumGlobalParameters())
    }


@pytest.mark.parametrize("offset", [0, 100])
def test_hot_atoms_cover_all_moved_fourier_terms_and_hydrogens(monkeypatch, offset):
    system, gk, graph, torsion = _torsion_system(monkeypatch, offset=offset)
    original = [torsion.getTorsionParameters(index) for index in range(torsion.getNumTorsions())]
    hot = omm_system._add_alchem_torsion_force(system, gk)

    assert hot == _expected_hot_atoms(graph, offset)
    representatives = {atom + offset for proper in graph.get_tfd_propers() for atom in proper}
    assert hot > representatives
    assert hot <= set(gk.ab.ligatoms)
    scaled = omm_system.get_force_from_system_by_name(system, "CustomTorsionForce")
    assert _global_parameters(scaled) == {"torsionLambda": 1.0}
    moved = [scaled.getTorsionParameters(index) for index in range(scaled.getNumTorsions())]
    assert hot == {atom for term in moved for atom in term[:4]}

    centers = {frozenset((term[1] + offset, term[2] + offset)) for term in graph.get_tfd_propers()}
    expected_moved = []
    for index, term in enumerate(original):
        current = torsion.getTorsionParameters(index)
        if frozenset(term[1:3]) in centers:
            assert current[:6] == term[:6]
            assert current[6].value_in_unit(unit.kilojoule_per_mole) == 0.0
            expected_moved.append(term)
        else:
            assert current == term
    assert len(moved) == len(expected_moved)
    for actual, expected in zip(moved, expected_moved):
        assert actual[:4] == expected[:4]
        np.testing.assert_array_equal(
            actual[4],
            [expected[6].value_in_unit(unit.kilojoule_per_mole), expected[4], expected[5].value_in_unit(unit.radian)],
        )


@pytest.mark.parametrize("offset", [0, 100])
@pytest.mark.parametrize("add_propers", [False, True])
def test_star_impropers_keep_original_parameters_in_every_order(monkeypatch, offset, add_propers):
    system, gk, graph, torsion = _torsion_system(monkeypatch, "CC(=O)NCC", offset, add_propers)
    center, *neighbors = graph.get_impropers()[0]
    centers = {frozenset(proper[1:3]) for proper in graph.get_tfd_propers()}
    improper_orders = list(permutations((center, *neighbors)))
    assert any(frozenset(order[1:3]) in centers for order in improper_orders)
    first_improper = torsion.getNumTorsions()
    for order in improper_orders:
        torsion.addTorsion(*(atom + offset for atom in order), 2, 0.5, 0.37)
    original = [torsion.getTorsionParameters(index) for index in range(first_improper, torsion.getNumTorsions())]

    hot = omm_system._add_alchem_torsion_force(system, gk)

    for index, parameters in enumerate(original, first_improper):
        assert torsion.getTorsionParameters(index) == parameters
    assert hot == (_expected_hot_atoms(graph, offset) if add_propers else set())
    scaled = omm_system.get_force_from_system_by_name(system, "CustomTorsionForce")
    if not add_propers:
        assert scaled is None


def test_linear_tfd_centers_are_excluded_without_changing_other_centers(monkeypatch):
    system, gk, graph, torsion = _torsion_system(monkeypatch)
    linear_proper = tuple(reversed(graph.get_tfd_propers()[0]))
    monkeypatch.setattr(MoleculeGraph, "get_linear_propers", lambda _graph: [linear_proper])
    original = [torsion.getTorsionParameters(index) for index in range(torsion.getNumTorsions())]

    hot = omm_system._add_alchem_torsion_force(system, gk)

    assert hot == _expected_hot_atoms(graph)
    for index, parameters in enumerate(original):
        if frozenset(parameters[1:3]) == frozenset(linear_proper[1:3]):
            assert torsion.getTorsionParameters(index) == parameters


@pytest.mark.parametrize("case", ["no-force", "no-ligand", "empty-ligand", "rigid"])
def test_no_eligible_torsions_returns_empty_set_and_adds_no_force(monkeypatch, case):
    system, gk, _, _ = _torsion_system(monkeypatch, "c1ccccc1" if case == "rigid" else "CCCC")
    if case == "no-force":
        system.removeForce(0)
    if case in {"no-ligand", "empty-ligand"}:
        gk.ab.ligatoms = None if case == "no-ligand" else []
    before = XmlSerializer.serialize(system)

    assert omm_system._add_alchem_torsion_force(system, gk) == set()
    assert XmlSerializer.serialize(system) == before


_CHARGES = [0.12, -0.10, 0.08, 0.07, -0.09, 0.06, 0.04, -0.05, 0.0, 0.03, 0.02, -0.02, 0.0, 0.05, 0.03, 0.07]
_ALCHEM = [0, 1, 2, 3, 4, 5, 8, 9, 12, 13, 14, 15]
_HOT = {0, 1, 2, 8, 12, 14}
_EPSILONS = [0.02, 0.05, 0.03, 0.04, 0.0, 0.0, 0.06, 0.0]
_SIGMAS = [0.15, 0.20, 0.22, 0.18, 0.17, 0.17, 0.19, 0.21]


def _nonbonded_force(periodic=False, fudge=5.0 / 6.0):
    force = NonbondedForce()
    force.setNonbondedMethod(NonbondedForce.PME if periodic else NonbondedForce.CutoffNonPeriodic)
    force.setCutoffDistance(1.0)
    for charge in _CHARGES:
        force.addParticle(charge, 0.2, 0.1)
    for index, (sigma, epsilon) in enumerate(zip(_SIGMAS, _EPSILONS)):
        p1, p2 = 2 * index, 2 * index + 1
        charge = 0.0 if index in (4, 5, 6) else fudge * _CHARGES[p1] * _CHARGES[p2]
        force.addException(p1, p2, charge, sigma, epsilon)
    return force


def _make_forces(nbforce, hot_atoms=None, alchem_atoms=None, schedules=None, index=1, **kwargs):
    return omm_system._make_perturb_nonbonded_force(
        nbforce,
        nbforce.getNumParticles(),
        _ALCHEM if alchem_atoms is None else alchem_atoms,
        _schedules() if schedules is None else schedules,
        index,
        hot_atoms=hot_atoms,
        enable_alchem_water=kwargs.pop("enable_alchem_water", False),
        **kwargs,
    )


def _bond_pairs(force, compound=False):
    if compound:
        return {tuple(force.getBondParameters(index)[0]) for index in range(force.getNumBonds())}
    return {tuple(force.getBondParameters(index)[:2]) for index in range(force.getNumBonds())}


def _positions(periodic=False, distance=0.35):
    positions = np.zeros((len(_CHARGES), 3))
    for index in range(len(_CHARGES) // 2):
        x = 7.85 if periodic else 0.1
        positions[2 * index] = (x, 0.5 * index, 0.2)
        positions[2 * index + 1] = ((x + distance) % 8.0, 0.5 * index, 0.2)
    return positions


def _context(forces, positions):
    system = System()
    system.setDefaultPeriodicBoxVectors((8, 0, 0), (0, 8, 0), (0, 0, 8))
    for _ in positions:
        system.addParticle(12.0)
    for group, force in enumerate(forces, 1):
        force.setForceGroup(group)
        system.addForce(force)
    integrator = VerletIntegrator(0.001)
    context = Context(system, integrator, Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    return system, integrator, context


def _energy_and_forces(context, group):
    state = context.getState(getEnergy=True, getForces=True, groups=1 << group)
    return (
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
    )


def _analytical_state(nbforce, positions, pair_indices, scales, coulomb, periodic):
    energy = 0.0
    forces = np.zeros_like(positions)
    for index, scale in zip(pair_indices, scales):
        p1, p2, charge, sigma, epsilon = nbforce.getExceptionParameters(index)
        displacement = positions[p2] - positions[p1]
        if periodic:
            displacement -= 8.0 * np.round(displacement / 8.0)
        distance = np.linalg.norm(displacement)
        if distance > 1.0:
            continue
        if coulomb:
            pair_energy = 138.93545764438198 * charge.value_in_unit(unit.elementary_charge**2) / distance
            derivative = -pair_energy / distance
        else:
            sr6 = (sigma.value_in_unit(unit.nanometer) / distance)**6
            eps = epsilon.value_in_unit(unit.kilojoule_per_mole)
            pair_energy = 4 * eps * (sr6**2 - sr6)
            derivative = 24 * eps * (sr6 - 2 * sr6**2) / distance
        energy += scale * pair_energy
        force = scale * derivative * displacement / distance
        forces[p1] += force
        forces[p2] -= force
    return energy, forces


def _assert_state(actual, expected):
    assert actual[0] == pytest.approx(expected[0], rel=0.0, abs=1.e-12)
    np.testing.assert_allclose(actual[1], expected[1], rtol=0.0, atol=1.e-12)
    assert np.all(np.isfinite(actual[1]))


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("fudge", [5.0 / 6.0, 0.5])
def test_pair_routing_preserves_ordinary_schemas_and_plugin_exclusions(plugin_instances, periodic, fudge):
    nbforce = _nonbonded_force(periodic, fudge)
    before = XmlSerializer.serialize(nbforce)
    forces = _make_forces(nbforce, hot_atoms=_HOT)
    assert len(forces) == 5
    perturb, ordinary_coulomb, ordinary_lj, alchem_coulomb, alchem_lj = forces
    assert XmlSerializer.serialize(nbforce) == before
    assert _bond_pairs(ordinary_coulomb) == {(6, 7), (10, 11)}
    assert _bond_pairs(alchem_coulomb, compound=True) == {(0, 1), (2, 3), (4, 5), (14, 15)}
    assert _bond_pairs(ordinary_lj) == {(4, 5), (6, 7), (10, 11)}
    assert _bond_pairs(alchem_lj) == {(0, 1), (2, 3), (12, 13)}
    assert ordinary_coulomb.getEnergyFunction() == "step(cutoff-r)*Eq;Eq=ONE_4PI_EPS0*chargeprod/r;"
    assert ordinary_lj.getEnergyFunction() == "step(cutoff-r)*Eq;Eq=4*epsilon*((sigma/r)^12-(sigma/r)^6);"
    for force, names in ((ordinary_coulomb, ["chargeprod"]), (ordinary_lj, ["sigma", "epsilon"])):
        assert [force.getPerBondParameterName(i) for i in range(force.getNumPerBondParameters())] == names
        assert "torsionLambda" not in _global_parameters(force)
        assert "replica_id" not in _global_parameters(force)
    assert alchem_coulomb.getName() == "alchem_coulomb_14_force"
    assert alchem_lj.getName() == "alchem_lj_14_force"
    assert "torsionLambda" not in _global_parameters(alchem_coulomb)
    assert "replica_id" not in _global_parameters(alchem_lj)
    assert [alchem_coulomb.getTabulatedFunctionName(i) for i in range(alchem_coulomb.getNumTabulatedFunctions())
           ] == ["lambdaA_charge", "lambdaB_charge", "lambdaC_charge"]
    for index, key in enumerate(("lambdaA_charge", "lambdaB_charge", "lambdaC_charge")):
        assert list(alchem_coulomb.getTabulatedFunction(index).getFunctionParameters()) == _schedules()[key]
    for index in range(alchem_coulomb.getNumBonds()):
        atoms, parameters = alchem_coulomb.getBondParameters(index)
        assert parameters[0] == pytest.approx(fudge, rel=0.0, abs=1.e-15)
        assert list(parameters[1:]) == [_CHARGES[atoms[0]], 0.0, 0.0, _CHARGES[atoms[1]], 0.0, 0.0]
    assert [alchem_lj.getBondParameters(i)[2][-1] for i in range(alchem_lj.getNumBonds())] == [2.0, 1.0, 1.0]
    for force in forces[1:]:
        assert force.usesPeriodicBoundaryConditions() is periodic
        assert _global_parameters(force)["cutoff"] == 1.0
    assert len(perturb.particles) == len(_CHARGES)
    for index, (p1, p2, charge, sigma, epsilon) in enumerate(perturb.exceptions):
        original = nbforce.getExceptionParameters(index)
        assert (p1, p2, sigma) == (original[0], original[1], original[3])
        assert charge == epsilon == 0.0


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("fudge", [5.0 / 6.0, 0.5])
def test_reference_energy_and_forces_have_independent_charge_and_torsion_controls(plugin_instances, periodic, fudge):
    nbforce = _nonbonded_force(periodic, fudge)
    schedules = _schedules()
    forces = _make_forces(nbforce, hot_atoms=_HOT)
    assert len(forces) == 5
    torsion = CustomTorsionForce("torsionLambda * 0.13 * (1 + cos(theta - 0.2))")
    torsion.addGlobalParameter("torsionLambda", 1.0)
    torsion.addTorsion(0, 1, 2, 3, [])
    system, integrator, context = _context([*forces, torsion], _positions(periodic))
    assert system.getNumForces() == 6
    assert context.getParameter("replica_id") == 1.0
    assert context.getParameter("torsionLambda") == 1.0
    assert list(context.getParameters()).count("replica_id") == 1
    assert list(context.getParameters()).count("torsionLambda") == 1
    assert _global_parameters(forces[0])["replica_id"] == _global_parameters(forces[3])["replica_id"] == 1.0
    initial_torsion = _energy_and_forces(context, 6)
    assert abs(initial_torsion[0]) > 0.0 and np.max(np.abs(initial_torsion[1])) > 0.0
    for distance in (0.35, 1.25):
        positions = _positions(periodic, distance)
        context.setPositions(positions)
        context.setParameter("torsionLambda", 1.0)
        unscaled_torsion = _energy_and_forces(context, 6)
        for index, lambda_a in enumerate(schedules["lambdaA_charge"]):
            context.setParameter("replica_id", index)
            for lam in (1.0, 0.5, 1.0 / 3.0, 0.0, -1.e-16):
                context.setParameter("torsionLambda", lam)
                _assert_state(_energy_and_forces(context, 2),
                              _analytical_state(nbforce, positions, [3, 5], [1.0, 1.0], True, periodic))
                _assert_state(_energy_and_forces(context, 3),
                              _analytical_state(nbforce, positions, [2, 3, 5], [1.0] * 3, False, periodic))
                _assert_state(_energy_and_forces(context, 4),
                              _analytical_state(nbforce, positions, [0, 1, 2, 7], [lambda_a**2] * 4, True, periodic))
                _assert_state(
                    _energy_and_forces(context, 5),
                    _analytical_state(
                        nbforce, positions, [0, 1, 6],
                        [lam, math.sqrt(max(lam, 0.0)), math.sqrt(max(lam, 0.0))], False, periodic))
                _assert_state(_energy_and_forces(context, 6), (unscaled_torsion[0] * lam, unscaled_torsion[1] * lam))
    del context, integrator


@pytest.mark.parametrize("ligand_charge", [0.3, -0.3])
@pytest.mark.parametrize("compensate_water", [False, True])
def test_general_abc_charges_match_dummy_ordinary_and_compensated_water_states(plugin_instances, ligand_charge,
                                                                               compensate_water):
    charges = [ligand_charge, -0.8, 0.4, 0.4]
    nbforce = NonbondedForce()
    for charge in charges:
        nbforce.addParticle(charge, 0.2, 0.1)
    for atom in (1, 2, 3):
        nbforce.addException(0, atom, 0.5 * ligand_charge * charges[atom], 0.2, 0.0)
    schedules = {
        "lambdaA_charge": [1.0, 0.4, 0.7, 0.0],
        "lambdaB_charge": [0.0, 0.2, 0.0, 1.0],
        "lambdaC_charge": [0.0, 0.4, 0.3, 0.0],
        "lambdaA_vdw": [1.0] * 4,
        "lambdaB_vdw": [0.0] * 4,
        "rest2_scale": [1.0] * 4,
    }
    forces = _make_forces(nbforce,
                          alchem_atoms=[0],
                          schedules=schedules,
                          enable_alchem_water=compensate_water,
                          OHH_list=[(1, 2, 3)])
    assert len(forces) == 5
    expected_b = charges.copy()
    if compensate_water:
        if ligand_charge > 0:
            expected_b[1] += ligand_charge
        else:
            expected_b[2] += ligand_charge / 2.0
            expected_b[3] += ligand_charge / 2.0
    alchem_coulomb = forces[3]
    assert alchem_coulomb.getNumBonds() == 3
    for index in range(3):
        atoms, parameters = alchem_coulomb.getBondParameters(index)
        atom = index + 1
        assert list(atoms) == [0, atom]
        expected = [
            0.5, ligand_charge, 0.0, 0.0, charges[atom], expected_b[atom], 0.5 * (charges[atom] + expected_b[atom])
        ]
        np.testing.assert_allclose(parameters, expected, rtol=0.0, atol=1.e-15)
        particle = plugin_instances[-1].getParticleParameters(atom)
        assert particle[0].value_in_unit(unit.elementary_charge) == charges[atom]
        assert particle[3].value_in_unit(unit.elementary_charge) == pytest.approx(expected_b[atom])
    positions = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.0, 0.8]])
    _, integrator, context = _context(forces, positions)
    for index in range(4):
        context.setParameter("replica_id", index)
        a, b, c = [schedules[key][index] for key in ("lambdaA_charge", "lambdaB_charge", "lambdaC_charge")]
        weights = [
            a * (a * charges[atom] + b * expected_b[atom] + c * (charges[atom] + expected_b[atom]) / 2.0) /
            charges[atom] for atom in (1, 2, 3)
        ]
        _assert_state(_energy_and_forces(context, 4),
                      _analytical_state(nbforce, positions, [0, 1, 2], weights, True, False))
    del context, integrator


@pytest.mark.parametrize("hot_atoms", [None, set()], ids=["none", "empty"])
@pytest.mark.parametrize("with_alchemy", [False, True])
def test_single_window_empty_forces_and_xml_round_trip(plugin_instances, hot_atoms, with_alchemy):
    nbforce = _nonbonded_force()
    schedules = {key: values[:1] for key, values in _schedules().items()}
    forces = _make_forces(nbforce,
                          hot_atoms=hot_atoms,
                          alchem_atoms=_ALCHEM if with_alchemy else [],
                          schedules=schedules,
                          index=0)
    assert len(forces) == 5
    assert forces[4].getNumBonds() == 0
    assert _global_parameters(forces[4])["torsionLambda"] == 1.0
    if not with_alchemy:
        assert forces[3].getNumBonds() == 0
    system, integrator, context = _context(forces, _positions())
    context.setParameter("torsionLambda", 0.0)
    _assert_state(_energy_and_forces(context, 5), (0.0, np.zeros((16, 3))))
    xml = XmlSerializer.serialize(system)
    restored = XmlSerializer.deserialize(xml)
    second_integrator = VerletIntegrator(0.001)
    second_context = Context(restored, second_integrator, Platform.getPlatformByName("Reference"))
    second_context.setPositions(_positions())
    assert second_context.getParameter("replica_id") == 0.0
    assert second_context.getParameter("torsionLambda") == 1.0
    assert restored.getForce(3).getNumTabulatedFunctions() == 3
    assert restored.getForce(4).getNumBonds() == 0
    _assert_state(_energy_and_forces(second_context, 4), _energy_and_forces(context, 4))
    _assert_state(_energy_and_forces(second_context, 5), (0.0, np.zeros((16, 3))))
    del context, second_context, integrator, second_integrator


def test_default_call_without_hot_argument_returns_five_forces(plugin_instances):
    nbforce = _nonbonded_force()
    result = omm_system._make_perturb_nonbonded_force(nbforce, 16, _ALCHEM, _schedules(), 1, enable_alchem_water=False)
    assert len(result) == 5
    assert result[4].getNumBonds() == 0
    assert _global_parameters(result[4])["torsionLambda"] == 1.0


@pytest.mark.parametrize("hot_atoms", [{6}, {-1}, {0, 99}])
def test_nonligand_hot_atoms_are_rejected(plugin_instances, hot_atoms):
    with pytest.raises(ValueError, match="hot_atoms must be a subset of alchem_atoms"):
        _make_forces(_nonbonded_force(), hot_atoms=hot_atoms)


def test_nonzero_exception_with_zero_state_a_product_is_rejected(plugin_instances):
    nbforce = _nonbonded_force()
    nbforce.setParticleParameters(0, 0.0, 0.2, 0.1)
    with pytest.raises(ValueError, match="Cannot infer fudge_qq"):
        _make_forces(nbforce, hot_atoms=_HOT)


def test_openmm_testkit_exports_discrete_table_stub():
    from felis.tests.testkit import openmm as shim

    assert hasattr(shim, "Discrete1DFunction")


def _real_ligand_system(tmp_path, offset):
    fixtures = Path(__file__).with_name("testdata")
    topology = tmp_path / "ejm_31.top"
    topology.write_text('[ defaults ]\n1 2 yes 0.5 0.8333333333333333\n'
                        f'#include "{fixtures / "ejm_31.itp"}"\n'
                        '[ system ]\nejm_31\n[ molecules ]\nMOL 1\n')
    ligand = GromacsTopFile(str(topology)).createSystem()
    original_torsion = omm_system.get_force_from_system_by_name(ligand, "PeriodicTorsionForce")
    original_nb = omm_system.get_force_from_system_by_name(ligand, "NonbondedForce")
    system, torsion, nbforce = System(), PeriodicTorsionForce(), NonbondedForce()
    for _ in range(offset):
        system.addParticle(12.0)
        nbforce.addParticle(0.0, 0.2, 0.0)
    for atom in range(ligand.getNumParticles()):
        system.addParticle(ligand.getParticleMass(atom))
        nbforce.addParticle(*original_nb.getParticleParameters(atom))
    for index in range(original_nb.getNumExceptions()):
        p1, p2, charge, sigma, epsilon = original_nb.getExceptionParameters(index)
        nbforce.addException(p1 + offset, p2 + offset, charge, sigma, epsilon)
    for index in range(original_torsion.getNumTorsions()):
        p1, p2, p3, p4, *parameters = original_torsion.getTorsionParameters(index)
        torsion.addTorsion(p1 + offset, p2 + offset, p3 + offset, p4 + offset, *parameters)
    system.addForce(torsion)
    system.addForce(nbforce)
    gk = GlobalKeys()
    gk.ab.ligatoms = list(range(offset, offset + ligand.getNumParticles()))
    gk.filename.monomer = str(fixtures / "ejm_31.sdf")
    return system, gk, nbforce


@pytest.mark.parametrize("offset", [0, 100])
def test_real_ejm31_hot_atoms_and_independent_pair_counts(tmp_path, plugin_instances, offset):
    system, gk, nbforce = _real_ligand_system(tmp_path, offset)
    hot = omm_system._add_alchem_torsion_force(system, gk)
    assert len(hot) == 17
    assert hot <= set(gk.ab.ligatoms)
    torsion = omm_system.get_force_from_system_by_name(system, "CustomTorsionForce")
    assert hot == {
        atom for index in range(torsion.getNumTorsions()) for atom in torsion.getTorsionParameters(index)[:4]
    }
    _, ordinary_coulomb, ordinary_lj, alchem_coulomb, alchem_lj = _make_forces(nbforce,
                                                                               hot_atoms=hot,
                                                                               alchem_atoms=gk.ab.ligatoms)
    assert ordinary_coulomb.getNumBonds() == 0
    assert alchem_coulomb.getNumBonds() == 64
    assert alchem_lj.getNumBonds() == 55
    hot_counts = [alchem_lj.getBondParameters(i)[2][-1] for i in range(alchem_lj.getNumBonds())]
    assert hot_counts.count(1.0) == 31
    assert hot_counts.count(2.0) == 24
    cold_lj = [
        ordinary_lj.getBondParameters(i)
        for i in range(ordinary_lj.getNumBonds())
        if abs(ordinary_lj.getBondParameters(i)[2][1]) > 0.0
    ]
    assert len(cold_lj) == 9
    for index in range(alchem_coulomb.getNumBonds()):
        assert alchem_coulomb.getBondParameters(index)[1][0] == pytest.approx(5.0 / 6.0, rel=0.0, abs=1.e-15)


@pytest.mark.parametrize("custom_schedule", [False, True])
@pytest.mark.parametrize("smiles", ["CCCC", "c1ccccc1"], ids=["flexible", "rigid"])
@pytest.mark.parametrize("backend", ["omm", "cupo"])
@pytest.mark.parametrize("lrc_enabled", [False, True])
def test_public_builder_adds_both_named_forces_and_preserves_schedule_selection(monkeypatch, plugin_instances,
                                                                                custom_schedule, smiles, backend,
                                                                                lrc_enabled):
    system, gk, graph, _ = _torsion_system(monkeypatch, smiles, offset=100)
    nbforce = NonbondedForce()
    nbforce.setNonbondedMethod(NonbondedForce.PME)
    for _ in range(system.getNumParticles()):
        nbforce.addParticle(0.0, 0.2, 0.1)
    nbforce.addException(0, 3, 0.003, 0.2, 0.1)
    for p1, p2 in graph.get_nonbonded14_pairs():
        nbforce.addException(p1 + 100, p2 + 100, 0.0, 0.2, 0.1)
    system.addForce(nbforce)
    gk.ab.lambda_schedules = _schedules()
    gk.ab.ilam = 1
    gk.openmm.perturb_nonbonded_backend = backend
    gk.openmm.perturb_nonbonded_lrc = lrc_enabled
    gk.integrator.npt = False
    gk.relocation_mc.enable = False
    custom = _schedules() if custom_schedule else None
    if custom is not None:
        custom["lambdaA_charge"] = [0.8, 0.6, 0.4, 0.2]
        custom["lambdaB_charge"] = [0.2, 0.4, 0.6, 0.8]
    topology = omm_system.Topology()
    monkeypatch.setattr(omm_system, "_get_system_topology", lambda _gk: (system, topology))
    monkeypatch.setattr(gk.filename, "getListOfOHH", lambda: [])
    built, actual_topology = omm_system.get_system_topology(gk,
                                                            enable_perturb_nonbonded=True,
                                                            customLambdaSchedules=custom)
    assert built is system and actual_topology is topology
    expected_hot = _expected_hot_atoms(graph, offset=100)
    names = ["PeriodicTorsionForce"] + (["CustomTorsionForce"] if expected_hot else [])
    names += [
        "PerturbNonbondedForce", "CustomBondForce", "CustomBondForce", "alchem_coulomb_14_force", "alchem_lj_14_force",
        "CMMotionRemover"
    ]
    forces = list(system.getForces())
    assert [force.getName() for force in forces] == names
    assert [force.getForceGroup() for force in forces] == list(range(1, len(forces))) + [0]
    selected = custom if custom is not None else gk.ab.lambda_schedules
    perturb = plugin_instances[-1]
    expected_backend = perturb.CuPO if backend == "cupo" else perturb.OMM
    assert perturb.settings.get("backend") == expected_backend
    assert perturb.settings.get("dispersion_correction") is lrc_enabled
    assert perturb.settings.get("exceptions_pbc", False) is (backend == "cupo")
    alchem_coulomb = omm_system.get_force_from_system_by_name(system, "alchem_coulomb_14_force")
    alchem_lj = omm_system.get_force_from_system_by_name(system, "alchem_lj_14_force")
    assert list(alchem_coulomb.getTabulatedFunction(0).getFunctionParameters()) == selected["lambdaA_charge"]
    assert plugin_instances[-1].schedules[0] == selected["lambdaA_charge"]
    assert _global_parameters(alchem_coulomb)["replica_id"] == 1.0
    assert _global_parameters(alchem_lj)["torsionLambda"] == 1.0
    if expected_hot:
        assert alchem_lj.getNumBonds() > 0
        for index in range(alchem_lj.getNumBonds()):
            p1, p2, parameters = alchem_lj.getBondParameters(index)
            assert parameters[-1] == (p1 in expected_hot) + (p2 in expected_hot)
    else:
        assert alchem_lj.getNumBonds() == 0
