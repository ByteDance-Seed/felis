# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Prevent vanilla checkpoints from crossing nonbonded backends/Hamiltonians."""
import hashlib
import json
import xml.etree.ElementTree as ET

from openmm import XmlSerializer


def _definition_hash(obj):
    root = ET.fromstring(XmlSerializer.serialize(obj))
    # Checkpoints restore RNG state. A freshly generated initialization seed is
    # not a Hamiltonian change and must not block the existing resume workflow.
    for node in root.iter():
        for key in ("randomSeed", "seed"):
            node.attrib.pop(key, None)
    return hashlib.sha256(ET.tostring(root)).hexdigest()


def check_vanilla_identity(gk, simulation, directory, stem):
    identity = {
        "schema": 1,
        "nonbonded_backend": gk.openmm.nonbonded_backend,
        "dynamics_backend": gk.openmm.dynamics_backend,
        "report_interval": gk.integrator.nstep_per_snapshot,
        "system_sha256": _definition_hash(simulation.system),
        "integrator_sha256": _definition_hash(simulation.integrator),
    }
    path = directory / (stem + ".backend.json")
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Vanilla backend/System/integrator identity changed; use a fresh output directory")
        return
    existing = any((directory / (stem + ext)).exists() for ext in (".chk", ".dcd", ".csv"))
    if existing:
        if gk.openmm.nonbonded_backend == "cupo_native":
            raise ValueError("Cannot adopt existing vanilla outputs without backend identity for Native CuPO")
        # Preserve legacy stock resume behavior without certifying its provenance.
        return
    # Exclusive creation prevents silently overwriting another run's identity.
    with path.open("x") as handle:
        json.dump(identity, handle, indent=2, sort_keys=True)
        handle.write("\n")
