# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Translate the shared MD-step checkpoint interval to TSS update cadence."""


def checkpoint_interval_updates(checkpoint_steps: int, steps_per_update: int) -> int:
    """Validate step-based settings without modifying the common configuration."""
    for name, value in (("openmm.checkpoint_interval", checkpoint_steps), ("integrator.nstep_per_snapshot",
                                                                           steps_per_update)):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"TSS {name} must be a positive integer number of MD steps; got {value!r}")
    if checkpoint_steps % steps_per_update != 0:
        raise ValueError("TSS openmm.checkpoint_interval must be a positive multiple of "
                         "integrator.nstep_per_snapshot (both in MD steps); "
                         f"got {checkpoint_steps} and {steps_per_update}")
    return checkpoint_steps // steps_per_update
