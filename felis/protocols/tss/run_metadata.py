# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Versioned run identity for TSS checkpoints, independent of the sampler."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from felis.configs import GlobalKeys
from felis.protocols.tss.checkpointing import checkpoint_interval_updates

# Version 1 stored checkpoint_interval in TSS updates, not MD steps.
RUN_METADATA_VERSION = 2
WARMUP_RATIO = 0.05


def _is_integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _file_digest(filename: str) -> str | None:
    if filename is None:
        return None
    with Path(filename).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _topology_digests(filename: str) -> list[str] | None:
    """Hash the files actually read by the same GROMACS parser as the builder.

    Following regex matches for #include is insufficient: include search order,
    conditional defines and GMXDATA/GMXBIN affect which files define the system.
    Do not create an OpenMM System or Context here, only parse the topology.
    """
    if filename is None:
        return None
    from openmm.app import GromacsTopFile

    digests = []

    class FingerprintedTopology(GromacsTopFile):

        def _processFile(self, file):
            digests.append(_file_digest(file))
            return super()._processFile(file)

    FingerprintedTopology(str(filename))
    return digests


def build_run_metadata(gk: GlobalKeys) -> dict:
    """Snapshot effective settings, not a reference to mutable input config.

    Run length may increase. Seeds are deliberately excluded from compatibility:
    the default seed is randomized at each invocation, and TSS does not restore
    the OpenMM RNG state. They do not change the sampled Hamiltonians.
    """
    if gk.relocation_mc.enable:
        raise ValueError("TSS does not support RelocationMC; disable relocation_mc.enable or use HREMD")
    checkpoint_interval_updates(gk.openmm.checkpoint_interval, gk.integrator.nstep_per_snapshot)
    integrator = asdict(gk.integrator)
    requested_updates = integrator.pop("nsnapshots")
    randomseed = integrator.pop("randomseed")
    if not _is_integer(requested_updates) or requested_updates <= 0:
        raise ValueError("TSS nsnapshots must be a positive integer")
    openmm = asdict(gk.openmm)
    # HREMD-only controls and temporary paths do not define a TSS run.
    for key in ("resume", "exchange_interval", "tmp_directory"):
        openmm.pop(key)
    filenames = asdict(gk.filename)
    filenames.pop("stem")
    topology = filenames.pop("sys")
    metadata = {
        "version": RUN_METADATA_VERSION,
        "compatibility": {
            "integrator": integrator,
            "openmm": openmm,
            "ab": asdict(gk.ab),
            "posres": asdict(gk.posres),
            "boresch": asdict(gk.boresch),
            "tss": asdict(gk.tss),
            "input_sha256": {
                "sys": _topology_digests(topology),
                **{
                    name: _file_digest(filename) for name, filename in filenames.items()
                },
            },
        },
        "requested_updates": requested_updates,
        "warmup_updates": math.ceil(WARMUP_RATIO * requested_updates),
        "initial_randomseed": randomseed,
    }
    # Normalize tuples and reject NaN/Inf rather than recording an identity that
    # cannot be compared reliably or inspected outside the checkpoint pickle.
    metadata = json.loads(json.dumps(metadata, allow_nan=False))
    get_target_temperature(metadata)
    return metadata


def _require_version(metadata: dict) -> None:
    if not isinstance(metadata, dict):
        raise RuntimeError("Missing TSS run metadata; compatibility cannot be verified. Use a fresh output directory.")
    version = metadata.get("version")
    if not _is_integer(version) or version != RUN_METADATA_VERSION:
        raise RuntimeError(f"Unsupported TSS run metadata version: {version!r}; expected {RUN_METADATA_VERSION} "
                           "(checkpoint_interval in MD steps). Use a fresh output directory; "
                           "legacy update-based checkpoints cannot be resumed automatically.")
    if not isinstance(metadata.get("compatibility"), dict):
        raise RuntimeError("Invalid TSS run metadata: missing compatibility record")


def get_target_temperature(metadata: dict, override: float = None) -> float:
    """Use the recorded temperature; an override may confirm but not replace it."""
    _require_version(metadata)
    try:
        temperature = metadata["compatibility"]["integrator"]["targetT_K"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("Invalid TSS run metadata: missing target temperature") from exc
    if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not math.isfinite(temperature) or
            temperature <= 0):
        raise RuntimeError("Invalid TSS run metadata: target temperature must be finite and positive")
    if override is not None:
        if not math.isfinite(override) or override <= 0:
            raise ValueError("Target temperature override must be finite and positive")
        if override != temperature:
            raise ValueError(f"Target temperature conflicts with TSS run metadata: "
                             f"recorded={temperature} K, override={override} K")
    return float(temperature)


def _different_fields(saved, requested, prefix: str = "") -> list[str]:
    if isinstance(saved, dict) and isinstance(requested, dict):
        differences = []
        for key in sorted(saved.keys() | requested.keys()):
            name = f"{prefix}.{key}" if prefix else key
            if key not in saved or key not in requested:
                differences.append(f"{name}: missing from saved or requested configuration")
            else:
                differences.extend(_different_fields(saved[key], requested[key], name))
        return differences
    if saved == requested:
        return []
    return [f"{prefix}: saved={str(saved)[:160]}, requested={str(requested)[:160]}"]


def validate_resume_metadata(saved: dict, gk: GlobalKeys, completed_updates: int) -> dict:
    """Reject incompatible resumes before database cleanup or worker startup."""
    get_target_temperature(saved)
    for key in ("requested_updates", "warmup_updates"):
        if not _is_integer(saved.get(key)) or saved[key] <= 0:
            raise RuntimeError(f"Invalid TSS run metadata: {key} must be a positive integer")
    if saved["warmup_updates"] > saved["requested_updates"]:
        raise RuntimeError("Invalid TSS run metadata: warmup exceeds the requested run length")
    if not _is_integer(completed_updates) or not 0 <= completed_updates <= saved["requested_updates"]:
        raise RuntimeError("TSS completed updates are inconsistent with the saved run metadata")

    requested = build_run_metadata(gk)
    differences = _different_fields(saved["compatibility"], requested["compatibility"])
    if requested["requested_updates"] < saved["requested_updates"]:
        differences.append(f"integrator.nsnapshots: saved={saved['requested_updates']}, "
                           f"requested={requested['requested_updates']} (only extensions are supported)")
    if differences:
        raise RuntimeError("Incompatible TSS resume configuration:\n  " + "\n  ".join(differences))

    metadata = deepcopy(saved)
    metadata["requested_updates"] = requested["requested_updates"]
    # Preserve the original warmup boundary, even across multiple extensions.
    return metadata
