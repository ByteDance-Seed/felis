# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""The artifact doubles must execute, not bypass, the real identity guard."""
import copy
import json
import xml.etree.ElementTree as ET

import pytest

from felis.configs import GlobalKeys
from felis.tests.testkit import openmm as fake
from felis.tests.testkit.openmm.app import Simulation


@pytest.fixture
def identity_guard(monkeypatch):
    from felis.protocols.dyn import vanilla_identity

    monkeypatch.setattr(vanilla_identity, "XmlSerializer", fake.XmlSerializer)
    return vanilla_identity


def simulation():
    system = fake.System()
    system.addForce(fake.MonteCarloBarostat(1.0, 300.0, 25))
    integrator = fake.LangevinMiddleIntegrator(300.0, 0.5, 0.002)
    return Simulation(None, system, integrator)


def test_simulation_retains_system():
    system = fake.System()
    sim = Simulation(None, system, fake.Integrator())
    assert sim.system is system


def test_definition_is_deterministic_and_not_a_constant():
    sim = simulation()
    xml = fake.XmlSerializer.serialize(sim.system)
    assert ET.fromstring(xml).tag == "System"
    assert fake.XmlSerializer.serialize(copy.deepcopy(sim.system)) == xml
    sim.system.getForces()[0].pressure = 2.0
    assert fake.XmlSerializer.serialize(sim.system) != xml


def test_quantity_parameters_can_be_serialized():
    from openmm import unit

    integrator = fake.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picosecond)
    xml = fake.XmlSerializer.serialize(integrator)
    assert ET.fromstring(xml).tag == "LangevinMiddleIntegrator"
    assert fake.XmlSerializer.serialize(copy.deepcopy(integrator)) == xml


def test_unsupported_values_do_not_silently_hash_object_addresses():
    with pytest.raises(TypeError, match="Unsupported artifact definition object"):
        fake.XmlSerializer.serialize(object())
    integrator = fake.Integrator()
    integrator.unsupported = object()
    with pytest.raises(TypeError, match="Unsupported artifact definition value"):
        fake.XmlSerializer.serialize(integrator)


def test_identity_file_resume_and_seed_normalization(identity_guard, tmp_path):
    gk = GlobalKeys()
    sim = simulation()
    sim.integrator.setRandomNumberSeed(123)
    identity_guard.check_vanilla_identity(gk, sim, tmp_path, "case")
    path = tmp_path / "case.backend.json"
    original = path.read_text()
    identity = json.loads(original)
    assert identity["schema"] == 1
    assert identity["nonbonded_backend"] == "openmm"
    assert identity["system_sha256"] != identity["integrator_sha256"]
    sim.integrator.setRandomNumberSeed(456)
    gk.integrator.nsnapshots += 1
    identity_guard.check_vanilla_identity(gk, sim, tmp_path, "case")
    assert path.read_text() == original


@pytest.mark.parametrize("change", ["system", "dt", "temperature", "constraint", "backend", "interval"])
def test_identity_rejects_changed_definitions(identity_guard, tmp_path, change):
    gk = GlobalKeys()
    sim = simulation()
    identity_guard.check_vanilla_identity(gk, sim, tmp_path, "case")
    original = (tmp_path / "case.backend.json").read_text()
    if change == "system":
        sim.system.addForce(fake.CMMotionRemover())
    elif change == "dt":
        sim.integrator.setStepSize(0.004)
    elif change == "temperature":
        sim.integrator.setTemperature(310)
    elif change == "constraint":
        sim.integrator.setConstraintTolerance(1e-8)
    elif change == "backend":
        gk.openmm.nonbonded_backend = "cupo_native"
    else:
        gk.integrator.nstep_per_snapshot += 1
    with pytest.raises(ValueError, match="identity changed"):
        identity_guard.check_vanilla_identity(gk, sim, tmp_path, "case")
    assert (tmp_path / "case.backend.json").read_text() == original
