# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import logging

from .mp_simulations import MultiProcessSimulations
from felis.configs import GlobalKeys

logger = logging.getLogger(__name__)


def mainfunc(gk: GlobalKeys) -> None:

    mp_simu: MultiProcessSimulations = MultiProcessSimulations.from_global_keys(gk)
    logger.info(gk)
    logger.info(f"MultiProcessSimulations:\n{mp_simu}")

    mp_simu.run()


def test_mainfunc(gk: GlobalKeys) -> None:

    from openmm import Context
    from openmm import Platform
    from PerturbNonbondedPlugin import PerturbNonbondedForce

    from felis.utils.omm.omm_system import get_initial_pos_pbc
    from felis.utils.omm.omm_system import get_integrator
    from felis.utils.omm.omm_system import get_system_topology

    platform_name = gk.openmm.platform

    pos, pbc = get_initial_pos_pbc(gk)
    oplf = Platform.getPlatformByName(platform_name)

    lambda_schedules = {
        "lambdaA_charge": [1.0, 0.95, 0.90, 0.85, 0.80],
        "lambdaB_charge": [0.0, 0.05, 0.10, 0.15, 0.20],
        "lambdaC_charge": [0.0, 0.0, 0.0, 0.0, 0.0],
        "lambdaA_vdw": [1.0, 1.0, 1.0, 1.0, 1.0],
        "lambdaB_vdw": [0.0, 0.0, 0.0, 0.0, 0.0],
        "torsionLambda": [1.0, 1.0, 1.0, 1.0, 1.0],
        "reslam": [0.0, 0.0, 0.0, 0.0, 0.0],
        "rest2_scale": [1.0, 1.0, 1.0, 1.0, 1.0],
    }

    logger.info("Initializing Perturb Nonbonded System")
    oitg0 = get_integrator(gk)
    osys0, _otop0 = get_system_topology(gk, enable_perturb_nonbonded=True, customLambdaSchedules=lambda_schedules)
    for f in osys0.getForces():
        if f.getName() == "PerturbNonbondedForce":
            logger.info(f"Disabling dispersion correction for {f.getName()}")
            pf = PerturbNonbondedForce.cast(f)
            pf.setUseDispersionCorrection(False)
    octx0 = Context(osys0, oitg0, oplf)
    octx0.setPeriodicBoxVectors(*pbc)
    octx0.setPositions(pos)
    res0 = dict()
    for rung_id in range(5):
        octx0.setParameter("replica_id", rung_id)
        osta0 = octx0.getState(energy=True)
        energy = osta0.getPotentialEnergy()
        res0[rung_id] = energy
        logger.info(f"Perturb Nonbonded index={rung_id} energy={energy} diff={energy - res0[0]}")

    logger.info("Felis V1")
    res1 = dict()
    for rung_id in range(5):
        gk.ab.elam = lambda_schedules["lambdaA_charge"][rung_id]
        oitg1 = get_integrator(gk)
        osys1, _otop1 = get_system_topology(gk)
        octx1 = Context(osys1, oitg1, oplf)
        octx1.setPeriodicBoxVectors(*pbc)
        octx1.setPositions(pos)
        osta1 = octx1.getState(energy=True)
        energy = osta1.getPotentialEnergy()
        res1[rung_id] = energy
        logger.info(f"Felis V1 index={rung_id} energy={energy} diff={energy - res1[0]}")
