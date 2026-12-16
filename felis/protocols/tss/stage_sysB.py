# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Unregistered TSS protein-leg handler for the existing ABFE sysB stage."""

from pathlib import Path

from felis.configs import dump_config
from felis.protocols.abfe.config_types import ABFEInputConfig
from felis.protocols.abfe.job_context import JobContext
from felis.protocols.abfe_v2.recipes import get_tss_configs
from felis.protocols.boresch.main_boresch_restraints import BORESCH_CFG_JSON
from felis.protocols.tss.checkpointing import checkpoint_interval_updates


def run_sysB(acfg: ABFEInputConfig, job_context: JobContext, *, sdf_abs: str, num_lambdas: int) -> None:
    """Run TSS without changing the existing stage registry or output paths."""
    if acfg.rmc_enable:
        raise ValueError("TSS does not support RelocationMC; disable rmc_enable or use HREMD (tss_enable=0)")
    checkpoint_interval_updates(acfg.md_checkpoint_interval, acfg.md_traj_interval)
    tss_config = get_tss_configs(acfg.tss_enable, num_lambdas, acfg.tss_pro_coord_invariant)
    with (Path(job_context.prepare_dir) / "sysB_tss_config.json").open("w") as handle:
        dump_config(tss_config, handle)

    cmd = [
        "python3",
        "-m",
        "felis.app.dyn.tss",
        "--cfg",
        "prepare/sysB_lam.json",
        "prepare/sysB_ab_ligatoms.json",
        f"prepare/{BORESCH_CFG_JSON}",
        "prepare/sysB_tss_config.json",
        "--tkv",
        "s:filename.stem:b",
        f"s:filename.monomer:{sdf_abs}",
        "s:filename.sys:prepare/sysB.top",
        "s:filename.crd:prepare/sysB_em.pdb",
        "s:filename.atom_ids:prepare/sysB_atom_ids.json",
        "s:dir.trj:trj",
        f"i:openmm.checkpoint_interval:{acfg.md_checkpoint_interval}",
        f"s:openmm.tmp_directory:{acfg.omm_tmp_directory}",
        "i:integrator.npt:1",
        acfg.dt_tkv(),
        acfg.hmr_tkv(),
        f"i:integrator.nstep_per_snapshot:{acfg.md_traj_interval}",
        f"i:integrator.nsnapshots:{acfg.md_pro_nsnapshots}",
    ]
    if job_context.run_one_call(cmd) != 0:
        raise RuntimeError("sysB TSS failed")
