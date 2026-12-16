# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Shared integrator construction without system-building dependencies.

This is the single factory implementation for simulation runners. The public
``omm_system.get_integrator`` entrypoint re-exports it for existing callers,
while spawned workers can import this lightweight module directly.
"""

import logging

from openmm import BrownianIntegrator
from openmm import Integrator
from openmm import LangevinMiddleIntegrator
import openmm.unit as unit

from felis.configs import GlobalKeys
from felis.configs import IntegratorNameOption
from felis.configs import MinimizeRelaxOption
from felis.utils.omm.fire2_minimizer import FIRE2Integrator

logger = logging.getLogger(__name__)


def get_nvidia_plugin():
    # Import only for an explicitly selected backend; no silent stock fallback.
    try:
        import nv_openmm_plugin as nv
    except ImportError as exc:
        raise RuntimeError("An NVIDIA backend was selected, but "
                           "nv_openmm_plugin or its dependencies could not be imported. "
                           "Install the required plugin and dependencies, or explicitly "
                           "select another supported backend.") from exc
    nv._load()
    return nv


def get_integrator(gk: GlobalKeys) -> Integrator:
    itg = gk.integrator
    name = itg.name
    dt_ps = itg.dt_ps
    randomseed = itg.randomseed
    if gk.openmm.dynamics_backend == "nvidia":
        if IntegratorNameOption(name) != IntegratorNameOption.LangevinMiddleIntegrator:
            raise ValueError("NVIDIA dynamics currently require LangevinMiddleIntegrator")
        nv = get_nvidia_plugin()
        oitg = nv.LangevinMiddleIntegrator(
            itg.targetT_K * unit.kelvin,
            itg.friction_1_ps / unit.picosecond,
            dt_ps * unit.picosecond,
            comFrequency=1,
            seed=randomseed,
        )
        oitg.setConstraintTolerance(itg.constraint_tol)
        logger.info("NV LangevinMiddleIntegrator, COM removal every step")
        return oitg
    if (MinimizeRelaxOption(itg.minimize) == MinimizeRelaxOption.none and
            IntegratorNameOption(name) != IntegratorNameOption.LangevinMiddleIntegrator):
        raise ValueError("Production MD requires LangevinMiddleIntegrator; "
                         "BrownianIntegrator and FIRE2 are restricted to minimization/relaxation "
                         "(integrator.minimize=3 or 4)")
    if IntegratorNameOption(name) == IntegratorNameOption.LangevinMiddleIntegrator:
        targetT_K = itg.targetT_K
        friction_1_ps = itg.friction_1_ps
        oitg: Integrator = LangevinMiddleIntegrator(targetT_K, friction_1_ps, dt_ps)
        oitg.setConstraintTolerance(itg.constraint_tol)
        oitg.setRandomNumberSeed(randomseed)
        return oitg
    elif IntegratorNameOption(name) == IntegratorNameOption.BrownianIntegrator:
        targetT_K = 10.0
        friction_1_ps = 1000.
        dt_ps = 0.0001
        oitg: Integrator = BrownianIntegrator(targetT_K, friction_1_ps, dt_ps)
        return oitg
    elif IntegratorNameOption(name) == IntegratorNameOption.FIRE2:
        dt_start = 0.01 * unit.femtosecond
        dt_max = 0.5 * unit.femtosecond
        oitg: Integrator = FIRE2Integrator(dt_start, dt_max)
        return oitg
    raise NotImplementedError(name)
