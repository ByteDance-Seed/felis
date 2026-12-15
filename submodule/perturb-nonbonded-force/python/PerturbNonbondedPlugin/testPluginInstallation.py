# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: LGPL-3.0-or-later

import math
import os

import openmm
from openmm import unit

import PerturbNonbondedPlugin
from PerturbNonbondedPlugin import PerturbNonbondedForce


default_plugin_directory = openmm.Platform.getDefaultPluginsDirectory()
plugin_directory = os.environ.get(
    "PERTURB_NONBONDED_PLUGIN_DIR", os.environ.get("OPENMM_PLUGIN_DIR", default_plugin_directory)
)
openmm.Platform.loadPluginsFromDirectory(default_plugin_directory)
if os.path.abspath(plugin_directory) != os.path.abspath(default_plugin_directory):
    openmm.Platform.loadPluginsFromDirectory(plugin_directory)
load_cuda_plugin = os.environ.get("PERTURB_NONBONDED_SMOKE_LOAD_CUDA", "1") != "0"
failures = [entry for entry in openmm.Platform.getPluginLoadFailures() if "PerturbNonbonded" in entry]
if not load_cuda_plugin:
    failures = [entry for entry in failures if "CUDA" not in entry]
if failures:
    raise RuntimeError("PerturbNonbonded native plugin failed to load: " + "; ".join(failures))

force = PerturbNonbondedForce()
if force.getBackend() != PerturbNonbondedForce.OMM:
    raise RuntimeError("PerturbNonbondedForce did not default to the OMM backend")
force.setBackend(PerturbNonbondedForce.CuPO)
if force.getBackend() != PerturbNonbondedForce.CuPO:
    raise RuntimeError("PerturbNonbondedForce did not retain the CuPO backend")
force.setBackend(PerturbNonbondedForce.OMM)
force.addGlobalParameter("lambdaA_charge", 1.0)
force.addGlobalParameter("lambdaB_charge", 0.0)
force.addGlobalParameter("lambdaC_charge", 0.0)
force.addGlobalParameter("rest2_scale", 1.0)
force.addGlobalParameter("lambdaA_vdw", 1.0)
force.addGlobalParameter("lambdaB_vdw", 0.0)
force.addParticle(0.25, 0.30, 0.10, 0.25, 0.30, 0.10, False, False)
force.addParticle(-0.25, 0.30, 0.10, -0.25, 0.30, 0.10, False, False)
force.setNonbondedMethod(PerturbNonbondedForce.NoCutoff)

system = openmm.System()
system.addParticle(12.0)
system.addParticle(12.0)
system.addForce(force)
integrator = openmm.VerletIntegrator(0.001)
platform_name = "CUDA" if load_cuda_plugin else "Reference"
context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName(platform_name))
context.setPositions([openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(0.5, 0.0, 0.0)]*unit.nanometer)
energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
if not math.isfinite(energy):
    raise RuntimeError("PerturbNonbonded installation smoke test produced nonfinite energy")

if load_cuda_plugin:
    cupo_force = PerturbNonbondedForce()
    cupo_force.setBackend(PerturbNonbondedForce.CuPO)
    cupo_force.setNonbondedMethod(PerturbNonbondedForce.PME)
    cupo_force.setCutoffDistance(0.8)
    cupo_force.setUseDispersionCorrection(False)
    cupo_force.setExceptionsUsePeriodicBoundaryConditions(True)
    for name, value in (
        ("lambdaA_charge", 1.0),
        ("lambdaB_charge", 0.0),
        ("lambdaC_charge", 0.0),
        ("rest2_scale", 1.0),
        ("lambdaA_vdw", 1.0),
        ("lambdaB_vdw", 0.0),
    ):
        cupo_force.addGlobalParameter(name, value)
    cupo_force.addParticle(0.5, 0.30, 0.20, 0.0, 0.30, 0.0, True, False)
    cupo_force.addParticle(-0.5, 0.30, 0.20, 0.0, 0.30, 0.0, True, False)
    cupo_system = openmm.System()
    cupo_system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(3.2, 0.0, 0.0),
        openmm.Vec3(0.0, 3.2, 0.0),
        openmm.Vec3(0.0, 0.0, 3.2),
    )
    cupo_system.addParticle(12.0)
    cupo_system.addParticle(12.0)
    cupo_system.addForce(cupo_force)
    cupo_context = openmm.Context(
        cupo_system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("CUDA"),
        {"Precision": "mixed"},
    )
    cupo_context.setPositions([openmm.Vec3(0.0, 0.0, 0.0), openmm.Vec3(0.35, 0.0, 0.0)]*unit.nanometer)
    cupo_energy = cupo_context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not math.isfinite(cupo_energy):
        raise RuntimeError("PerturbNonbonded CuPO CUDA smoke test produced nonfinite energy")

print("PerturbNonbondedPlugin", PerturbNonbondedPlugin.__version__, "installation test passed on", platform_name)
