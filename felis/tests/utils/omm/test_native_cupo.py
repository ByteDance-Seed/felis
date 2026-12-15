# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""CPU contracts for vanilla-only native conversion; no optional plugin required."""
from types import SimpleNamespace

import openmm as mm
from openmm.app import Topology
import pytest

from felis.configs import GlobalKeys
from felis.utils.omm import omm_system as omm


def config():
    gk = GlobalKeys()
    gk.openmm.nonbonded_backend = "cupo_native"
    return gk


def system():
    result = mm.System()
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.PME)
    force.setUseDispersionCorrection(False)
    force.setExceptionsUsePeriodicBoundaryConditions(True)
    force.setReciprocalSpaceForceGroup(-1)
    for q in (.2, -.2):
        result.addParticle(12)
        force.addParticle(q, .3, .5)
    force.addException(0, 1, -.01, .25, .1)
    result.addForce(force)
    result.addForce(mm.HarmonicBondForce())
    return result


def test_defaults_are_unchanged():
    gk = GlobalKeys()
    gk.check()
    assert gk.openmm.nonbonded_backend == "openmm"
    assert gk.openmm.native_cupo_lrc is True
    assert gk.openmm.perturb_nonbonded_backend == "omm"


@pytest.mark.parametrize("key,value", [
    ("nonbonded_backend", "native"), ("platform", "CPU"),
    ("precision", "double"), ("native_cupo_lrc", "false"),
    ("native_cupo_lrc", 1), ("perturb_nonbonded_backend", "cupo"),
])
def test_invalid_config(key, value):
    gk = config()
    setattr(gk.openmm, key, value)
    with pytest.raises(ValueError):
        gk.check()


@pytest.mark.parametrize("scope", ["hremd", "perturb", "atoms", "ladder", "schedule", "custom", "rmc"])
def test_scope_rejected_before_reading_inputs(scope, monkeypatch):
    gk = config()
    kwargs = {"vanilla_md": True}
    if scope == "hremd":
        kwargs = {}
    elif scope == "perturb":
        kwargs["enable_perturb_nonbonded"] = True
    elif scope == "atoms":
        gk.ab.ligatoms = []
    elif scope == "ladder":
        gk.ab.lam_list = []
    elif scope == "schedule":
        gk.ab.lambda_schedules["lambdaA_charge"] = [1]
    elif scope == "custom":
        kwargs["customLambdaSchedules"] = {}
    elif scope == "rmc":
        gk.relocation_mc.enable = True
    monkeypatch.setattr(omm, "_get_system_topology", lambda g: pytest.fail("read input before scope check"))
    with pytest.raises(ValueError, match="vanilla|alchemical|RelocationMC"):
        omm.get_system_topology(gk, **kwargs)


@pytest.mark.parametrize("lrc", [False, True])
@pytest.mark.parametrize("npt", [False, True])
def test_conversion_policy_and_groups(monkeypatch, lrc, npt):
    gk = config()
    gk.openmm.native_cupo_lrc = lrc
    gk.integrator.npt = npt
    osys = system()
    observed = []

    def convert(source):
        observed.append(source.getUseDispersionCorrection())
        return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(source))

    monkeypatch.setattr(omm, "_get_nvidia_dynamics", lambda: SimpleNamespace(NonbondedForce=convert))
    monkeypatch.setattr(omm, "_get_system_topology", lambda g: (osys, Topology()))
    built, _ = omm.get_system_topology(gk, vanilla_md=True)
    assert observed == [False]
    nb = next(f for f in built.getForces() if isinstance(f, mm.NonbondedForce))
    assert nb.getForceGroup() == 1
    assert nb.getReciprocalSpaceForceGroup() == -1
    assert nb.getUseDispersionCorrection() is lrc
    assert nb.getExceptionsUsePeriodicBoundaryConditions()
    assert nb.getNumParticles() == 2 and nb.getNumExceptions() == 1
    assert any(isinstance(f, mm.MonteCarloBarostat) for f in built.getForces()) is npt
    assert any(isinstance(f, mm.CMMotionRemover) for f in built.getForces())


def test_default_path_does_not_import_native(monkeypatch):
    osys = system()
    monkeypatch.setattr(omm, "_get_system_topology", lambda g: (osys, Topology()))
    monkeypatch.setattr(omm, "_get_nvidia_dynamics", lambda: pytest.fail("optional import on default path"))
    built, _ = omm.get_system_topology(GlobalKeys(), vanilla_md=True)
    assert not built.getForce(0).getUseDispersionCorrection()


def test_missing_plugin_fails_without_mutation(monkeypatch):
    osys = system()
    before = mm.XmlSerializer.serialize(osys)

    def missing():
        raise ImportError("nv_openmm_plugin missing")

    monkeypatch.setattr(omm, "_get_nvidia_dynamics", missing)
    with pytest.raises(ImportError, match="missing"):
        omm._replace_native_cupo_nonbonded(osys, config())
    assert mm.XmlSerializer.serialize(osys) == before


@pytest.mark.parametrize("invalid", ["count", "method", "reciprocal", "direct"])
def test_unsupported_source_fails_before_import(monkeypatch, invalid):
    osys = system()
    if invalid == "count":
        osys.addForce(mm.NonbondedForce())
    elif invalid == "method":
        osys.getForce(0).setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    elif invalid == "direct":
        osys.getForce(0).setIncludeDirectSpace(False)
    else:
        osys.getForce(0).setReciprocalSpaceForceGroup(7)
    monkeypatch.setattr(omm, "_get_nvidia_dynamics", lambda: pytest.fail("loaded invalid source"))
    with pytest.raises(ValueError, match="exactly one|periodic PME|reciprocal"):
        omm._replace_native_cupo_nonbonded(osys, config())
