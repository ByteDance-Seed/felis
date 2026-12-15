# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Public-API regressions for cached lambda schedules on the Reference platform."""

import os

import numpy as np
import openmm as mm
import pytest
from openmm import unit
from PerturbNonbondedPlugin import PerturbNonbondedForce

NAMES = (
    "lambdaA_charge",
    "lambdaB_charge",
    "lambdaC_charge",
    "lambdaA_vdw",
    "lambdaB_vdw",
    "rest2_scale",
)
TABLES = (
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 1.0, 1.0],
    [0.0] * 4,
    [1.0, 1.0, 0.4, 0.0],
    [0.0, 0.0, 0.6, 1.0],
    [1.0] * 4,
)
INVALID_REPLICA_INDICES = (
    -1,
    4,
    0.5,
    -0.5,
    1.25,
    2.999999,
    np.nan,
    np.inf,
    -np.inf,
)

_LOADED_PLUGINS: set[str] = set()


def _ensure_plugin_loaded(env_vars: tuple[str, ...]) -> None:
    for var in env_vars:
        lib_path = os.environ.get(var, "").strip()
        if lib_path:
            if lib_path not in _LOADED_PLUGINS:
                mm.Platform.loadPluginLibrary(lib_path)
                _LOADED_PLUGINS.add(lib_path)
            return


def make_context(cached: bool, platform: str = "Reference"):
    if platform == "Reference":
        _ensure_plugin_loaded(("PERTURB_REFERENCE_PLUGIN_LIBRARY",))
    elif platform == "CUDA":
        _ensure_plugin_loaded(("PERTURB_CUDA_PLUGIN_LIBRARY", "PERTURB_PLUGIN_LIBRARY"))

    system, force = mm.System(), PerturbNonbondedForce()
    force.setNonbondedMethod(force.NoCutoff)
    force.setUseSwitchingFunction(False)
    force.setUseDispersionCorrection(False)
    force.setSoftcoreAlpha(1.0)
    force.enableEnergyConstantCache(cached)
    if cached:
        force.setLambdaSchedules(*TABLES)
        force.addGlobalParameter("replica_id", 0.0)
    else:
        for name, table in zip(NAMES, TABLES, strict=True):
            force.addGlobalParameter(name, table[0])
    for charge in (0.2, -0.2):
        system.addParticle(12.0)
        force.addParticle(charge, 0.3, 0.5, 0.0, 0.3, 0.0, True, False)
    system.addForce(force)
    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName(platform),
        {"Precision": "double"} if platform == "CUDA" else {},
    )
    context.setPositions([[0, 0, 0], [0.45, 0, 0]])
    return system, force, context


def potential(context):
    return (
        context.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
    )


def test_legacy_reference_api_retains_analytical_coupled_energy():
    _, _, context = make_context(False)
    expected = 138.93545764438198 * -0.04 / 0.45 + 4 * 0.5 * (
        (0.3 / 0.45) ** 12 - (0.3 / 0.45) ** 6
    )
    assert abs(potential(context) - expected) < 1e-6


def test_single_replica_schedule_matches_legacy_including_vdw_only_changes():
    _, force, scheduled = make_context(True)
    _, _, legacy = make_context(False)
    assert force.getNumGlobalParameters() == 1
    assert force.getGlobalParameterName(0) == "replica_id"
    for replica in (0, 1, 2, 3, 1, 0):
        scheduled.setParameter("replica_id", replica)
        for name, table in zip(NAMES, TABLES, strict=True):
            legacy.setParameter(name, table[replica])
        assert abs(potential(scheduled) - potential(legacy)) < 1e-6


@pytest.mark.cuda
def test_reference_schedule_matches_cuda_without_changing_cuda_kernel():
    _, _, reference = make_context(True)
    _, _, cuda = make_context(True, "CUDA")
    for replica in (0, 1, 2, 3):
        reference.setParameter("replica_id", replica)
        cuda.setParameter("replica_id", replica)
        assert abs(potential(reference) - potential(cuda)) < 1e-3
    assert abs(potential(cuda)) < 1e-3


def test_particle_updates_accept_the_typed_openmm_context():
    _, force, context = make_context(True)
    before = potential(context)
    force.setParticleParameters(0, 0.3, 0.3, 0.5, 0.0, 0.3, 0.0, True, False)
    force.updateParametersInContext(context)
    after = potential(context)
    expected = 138.93545764438198 * -0.06 / 0.45 + 4 * 0.5 * (
        (0.3 / 0.45) ** 12 - (0.3 / 0.45) ** 6
    )
    assert abs(after - expected) < 1e-6
    assert abs(after - before) > 1e-6


def test_context_getters_dispatch_to_the_native_non_pme_error():
    _, force, context = make_context(True)
    for getter in (force.getPMEParametersInContext, force.getLJPMEParametersInContext):
        # The error text proves native dispatch, not the old SWIG Context& TypeError.
        with pytest.raises(Exception, match="This Context is not using"):
            getter(context)


@pytest.mark.parametrize("index", INVALID_REPLICA_INDICES)
def test_reference_rejects_invalid_replica_without_out_of_bounds_access(index):
    _, _, context = make_context(True)
    context.setParameter("replica_id", index)
    with pytest.raises(mm.OpenMMException, match="replica_id"):
        potential(context)


@pytest.mark.parametrize("index", INVALID_REPLICA_INDICES)
def test_reference_recovers_valid_replica_after_invalid_index(index):
    _, _, legacy = make_context(False)
    expected = {}
    for replica in (0, 2):
        for name, table in zip(NAMES, TABLES, strict=True):
            legacy.setParameter(name, table[replica])
        expected[replica] = potential(legacy)

    # Recovery after a prior valid evaluation (both new and original valid indices).
    _, _, scheduled = make_context(True)
    assert abs(potential(scheduled) - expected[0]) < 1e-6
    scheduled.setParameter("replica_id", index)
    with pytest.raises(mm.OpenMMException, match="replica_id"):
        potential(scheduled)
    for replica in (2, 0):
        scheduled.setParameter("replica_id", replica)
        assert abs(potential(scheduled) - expected[replica]) < 1e-6

    # Recovery on a fresh Context whose very first evaluation throws.
    _, _, fresh = make_context(True)
    fresh.setParameter("replica_id", index)
    with pytest.raises(mm.OpenMMException, match="replica_id"):
        potential(fresh)
    for replica in (0, 2):
        fresh.setParameter("replica_id", replica)
        assert abs(potential(fresh) - expected[replica]) < 1e-6
