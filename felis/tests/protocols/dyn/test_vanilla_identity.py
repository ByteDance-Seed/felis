# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Backend/Hamiltonian guards without creating a GPU Context."""
from types import SimpleNamespace

import openmm as mm
import pytest

from felis.configs import GlobalKeys
from felis.protocols.dyn.vanilla_identity import check_vanilla_identity


def fixture():
    gk = GlobalKeys()
    gk.openmm.nonbonded_backend = "cupo_native"
    system = mm.System()
    system.addParticle(12)
    force = mm.NonbondedForce()
    force.addParticle(0, .3, .1)
    system.addForce(force)
    return gk, SimpleNamespace(system=system, integrator=mm.VerletIntegrator(.002))


def test_resume_and_extension(tmp_path):
    gk, sim = fixture()
    check_vanilla_identity(gk, sim, tmp_path, "run")
    gk.integrator.nsnapshots += 1
    (tmp_path / "run.chk").write_bytes(b"checkpoint")
    check_vanilla_identity(gk, sim, tmp_path, "run")


def test_initialization_seed_change_does_not_block_checkpoint_resume(tmp_path):
    gk, sim = fixture()
    sim.integrator = mm.LangevinMiddleIntegrator(300, 1, .002)
    sim.integrator.setRandomNumberSeed(123)
    check_vanilla_identity(gk, sim, tmp_path, "run")
    sim.integrator.setRandomNumberSeed(456)
    check_vanilla_identity(gk, sim, tmp_path, "run")


@pytest.mark.parametrize("change", ["backend", "dynamics", "system", "dt", "interval"])
def test_reject_identity_change(tmp_path, change):
    gk, sim = fixture()
    check_vanilla_identity(gk, sim, tmp_path, "run")
    if change == "backend":
        gk.openmm.nonbonded_backend = "openmm"
    elif change == "dynamics":
        gk.openmm.dynamics_backend = "nvidia"
    elif change == "system":
        sim.system.getForce(0).setUseDispersionCorrection(False)
    elif change == "dt":
        sim.integrator.setStepSize(.004)
    else:
        gk.integrator.nstep_per_snapshot += 1
    with pytest.raises(ValueError, match="identity changed"):
        check_vanilla_identity(gk, sim, tmp_path, "run")


def test_reject_unidentified_native_resume(tmp_path):
    gk, sim = fixture()
    (tmp_path / "run.chk").write_bytes(b"old")
    with pytest.raises(ValueError, match="without backend identity"):
        check_vanilla_identity(gk, sim, tmp_path, "run")
    assert not (tmp_path / "run.backend.json").exists()
    gk.openmm.nonbonded_backend = "openmm"
    check_vanilla_identity(gk, sim, tmp_path, "run")
    assert not (tmp_path / "run.backend.json").exists()
