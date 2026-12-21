# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Unregistered TSS water-leg handler for the existing ABFE sysA stage."""

from pathlib import Path

from felis.configs import dump_config
from felis.protocols.abfe.config_types import ABFEInputConfig
from felis.protocols.abfe.job_context import JobContext
from felis.protocols.abfe_v2.recipes import get_tss_configs
from felis.protocols.tss.checkpointing import checkpoint_interval_updates


def run_sysA(acfg: ABFEInputConfig, job_context: JobContext, *, sdf_abs: str, num_lambdas: int) -> None:
    """Run TSS after the ABFE stage has prepared its selected lambda schedule."""
    checkpoint_interval_updates(acfg.md_checkpoint_interval, acfg.md_traj_interval)
    tss_config = get_tss_configs(acfg.tss_enable, num_lambdas, acfg.tss_sol_coord_invariant)
    with (Path(job_context.prepare_dir) / "sysA_tss_config.json").open("w") as handle:
        dump_config(tss_config, handle)

    cmd = [
        "python3",
        "-m",
        "felis.app.dyn.tss",
        "--cfg",
        "prepare/sysA_lam.json",
        "prepare/sysA_ab_ligatoms.json",
        "prepare/sysA_tss_config.json",
        "--tkv",
        "s:filename.stem:a",
        f"s:filename.monomer:{sdf_abs}",
        "s:filename.sys:prepare/sysA.top",
        "s:filename.crd:prepare/sysA_em.pdb",
        "s:filename.atom_ids:prepare/sysA_atom_ids.json",
        "s:dir.trj:trj",
        f"i:openmm.checkpoint_interval:{acfg.md_checkpoint_interval}",
        f"s:openmm.tmp_directory:{acfg.omm_tmp_directory}",
        "i:integrator.npt:1",
        acfg.dt_tkv(),
        acfg.hmr_tkv(),
        f"i:integrator.nstep_per_snapshot:{acfg.md_traj_interval}",
        f"i:integrator.nsnapshots:{acfg.md_sol_nsnapshots}",
    ]
    # RelocationMC is sysB-only; never propagate its flags to the water leg.
    if job_context.run_one_call(cmd) != 0:
        raise RuntimeError("sysA TSS failed")
