# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import logging
import os
import shutil
from pathlib import Path

from felis.configs import GlobalKeys, dump_config
from felis.external.mda_tools import concatenate_trajectory_files
from felis.external.mda_tools import discard_initial_trajectory_frames
from felis.protocols.abfe.config_types import ABFEInputConfig
from felis.protocols.abfe.config_types import ABStage
from felis.protocols.abfe.config_types import ABStageExecutionBase
from felis.protocols.abfe.config_types import ABStageExecutionRegister
from felis.utils import get_visible_cuda_devices
from felis.utils.setup_logger import get_formatter, get_root_logger

def _constant_boresch_v2_lam_list(n_states: int) -> list[list[float]]:
    return [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0] for _ in range(n_states)]


@ABStageExecutionRegister(ABStage.boresch_em_v2)
class ABStageExecution_boresch_em_v2(ABStageExecutionBase):

    def __init__(self, acfg: ABFEInputConfig, **kwargs):
        super().__init__(**kwargs)
        self._acfg = acfg

    def exec(self):
        stage = self.stage
        planned_stages = self._planned_stages
        job_context = self._job_context
        acfg = self._acfg

        if stage not in planned_stages:
            return

        cfg = acfg.for_stage(stage)
        em_version = cfg.md_pro_em_version
        cmd = [
            "python3",
            "-m",
            "felis.app.dyn.vanilla",
            "--tkv",
            "s:filename.stem:sysB_boresch_em",
            "s:filename.sys:prepare/sysB.top",
            "s:filename.crd:prepare/sysB.gro",
            "s:dir.trj:trj",
            f"i:integrator.minimize:{em_version}",
            f"i:integrator.nsnapshots:{cfg.md_em_nsnapshots}",
            f"i:integrator.nstep_per_snapshot:{cfg.md_em_nstep_per_snapshot}",
            *cfg.integrator_common_tkv(include_npt=False, include_dt_hmr=False),
            *cfg.openmm_common_tkv(include_hremd=False),
            *cfg.relaxation_dynamics_tkv(em_version),
        ]
        if job_context.run_one_call(cmd) != 0:
            raise RuntimeError("Boresch energy minimization failed")
        shutil.copy(os.path.join(job_context.trj_dir, "sysB_boresch_em.pdb"),
                    os.path.join(job_context.prepare_dir, f"sysB_no_rstrn_em{em_version}.pdb"))

        job_context.write_stage_done(stage)

@ABStageExecutionRegister(ABStage.boresch_npt_v2)
class ABStageExecution_boresch_npt_v2(ABStageExecutionBase):

    def __init__(self, acfg: ABFEInputConfig, sdf_abs: str, np: int = 4, n_states: int = None, discard: int = None, **kwargs):
        super().__init__(**kwargs)
        self._acfg = acfg
        stage_cfg = acfg.for_stage(ABStage.boresch_npt_v2)
        self._discard = stage_cfg.boresch_discard_frames if discard is None else discard
        self._sdf_abs = sdf_abs
        self._n_states = stage_cfg.boresch_n_states if n_states is None else n_states

    def exec(self):
        stage = self.stage
        planned_stages = self._planned_stages
        job_context = self._job_context
        acfg = self._acfg

        if stage not in planned_stages:
            return

        cfg = acfg.for_stage(stage)
        if cfg.boresch_sampling_protocol == "hremd_same_temperature":
            self._exec_hremd()
        elif cfg.boresch_sampling_protocol == "long_npt":
            self._exec_long_npt()
        else:
            raise ValueError(f"Unknown boresch_sampling_protocol: {cfg.boresch_sampling_protocol}")

        job_context.write_stage_done(stage)

    def _stage_cfg(self) -> ABFEInputConfig:
        return self._acfg.for_stage(self.stage)

    def _base_tkv(self, cfg: ABFEInputConfig, nsnapshots: int) -> list[str]:
        sdf_abs = self._sdf_abs
        return [
            f"s:filename.monomer:{sdf_abs}",
            "s:filename.stem:sysB_boresch_npt",
            "s:filename.sys:prepare/sysB.top",
            "s:filename.crd:trj/sysB_boresch_em.pdb",
            "s:filename.atom_ids:prepare/sysB_atom_ids.json",
            "s:dir.trj:trj",
            *cfg.openmm_common_tkv(include_hremd=True),
            *cfg.integrator_common_tkv(include_npt=True, include_dt_hmr=True),
            f"i:integrator.nsnapshots:{nsnapshots}",
            f"i:integrator.nstep_per_snapshot:{cfg.md_boresch_traj_interval}",
        ]

    def _exec_long_npt(self):
        cfg = self._stage_cfg()
        job_context = self._job_context
        discard = self._discard

        cmd = [
            "python3",
            "-m",
            "felis.app.dyn.replica_simulation",
            "--cfg",
            "prepare/sysB_ab_ligatoms.json",
            "--tkv",
        ]
        cmd.extend(self._base_tkv(cfg, nsnapshots=cfg.md_boresch_nsnapshots * self._n_states))
        cmd.extend(cfg.backend_tkv())
        cmd.extend(["--rextkv", f"f:integrator.targetT_K:{cfg.md_temperature_K}"])

        if cfg.omm_platform == "CUDA":
            cuda_device_ids = get_visible_cuda_devices()
            if cuda_device_ids:
                device_id = cuda_device_ids[0]
            else:
                raise ValueError("No visible CUDA devices found.")
            boresch_npt_cmd = job_context.build_cuda_mps_command(cmd, gpu_id=[device_id])
        else:
            boresch_npt_cmd = cmd
        if job_context.run_one_call(boresch_npt_cmd) != 0:
            raise RuntimeError("Boresch long NPT simulation failed")

        sys_top = os.path.join(job_context.prepare_dir, "sysB.top")
        trj_dcd = os.path.join(job_context.trj_dir, "sysB_boresch_npt.dcd")
        gk = GlobalKeys()
        gk.filename.sys = sys_top
        discard_initial_trajectory_frames(gk, trj_dcd, discard)

    def _exec_hremd(self):
        cfg = self._stage_cfg()
        job_context = self._job_context
        n_states = self._n_states
        discard = self._discard

        lam_path = os.path.join(job_context.prepare_dir, "sysB_boresch_lam.json")
        with open(lam_path, "w") as f:
            dump_config({"ab": {"lam_list": _constant_boresch_v2_lam_list(n_states)}}, f, indent=4)

        cmd = [
            "python3",
            "-m",
            "felis.app.dyn.repex_v2",
            "--cfg",
            "prepare/sysB_boresch_lam.json",
            "prepare/sysB_ab_ligatoms.json",
            "--tkv",
        ]
        cmd.extend(self._base_tkv(cfg, nsnapshots=cfg.md_boresch_nsnapshots))
        cmd.extend(cfg.backend_tkv())
        cmd.extend(["--rextkv"])
        cmd.extend([f"f:integrator.targetT_K:{cfg.md_temperature_K}"] * n_states)

        if cfg.omm_platform == "CUDA":
            cuda_device_ids = get_visible_cuda_devices()
            if cuda_device_ids:
                gpu_ids = cuda_device_ids
            else:
                raise ValueError("No visible CUDA devices found.")
            boresch_npt_cmd = job_context.build_cuda_mps_command(cmd, gpu_id=gpu_ids)
        else:
            boresch_npt_cmd = cmd
        if job_context.run_one_call(boresch_npt_cmd) != 0:
            raise RuntimeError("Boresch HREMD simulation failed")

        sys_top = os.path.join(job_context.prepare_dir, "sysB.top")
        gk = GlobalKeys()
        gk.filename.sys = sys_top
        hremd_dir = Path(job_context.trj_dir) / "sysB_boresch_npt_hremd"
        trj_list = [str(hremd_dir / f"replica_{idx}" / "traj.dcd") for idx in range(n_states)]
        trj_dcd = os.path.join(job_context.trj_dir, "sysB_boresch_npt.dcd")
        concatenate_trajectory_files(gk, trj_list, trj_dcd, discard=discard)

@ABStageExecutionRegister(ABStage.boresch_post_process_v2)
class ABStageExecution_boresch_post_process_v2(ABStageExecutionBase):

    def __init__(self, acfg: ABFEInputConfig, **kwargs):
        super().__init__(**kwargs)
        self._acfg = acfg

    def exec(self):
        stage = self.stage
        planned_stages = self._planned_stages
        job_context = self._job_context
        acfg = self._acfg

        if stage not in planned_stages:
            return

        cfg = acfg.for_stage(stage)
        kr, ka, kdih = cfg.k_r_a_dih
        lig_sdf = str(Path(acfg.sdffile).absolute())
        sys_top = os.path.join(job_context.prepare_dir, "sysB.top")
        trj_dcd = os.path.join(job_context.trj_dir, "sysB_boresch_npt.dcd")

        gen_restrn_logger = get_root_logger()
        gen_restrn_logname = os.path.join(job_context.prepare_dir, "sys_boresch0.log")
        gen_restrn_handler = logging.FileHandler(gen_restrn_logname, mode="a")
        gen_restrn_handler.setFormatter(get_formatter(with_lineno=True))
        gen_restrn_logger.addHandler(gen_restrn_handler)
        try:
            from felis.protocols.boresch.main_boresch_restraints import generate_boresch_restraints

            generate_boresch_restraints(
                kr=kr,
                ka=ka,
                kdih=kdih,
                lig_sdf=lig_sdf,
                sys_top=sys_top,
                trj_dcd=trj_dcd,
                atom_ids_json=os.path.join(job_context.prepare_dir, "sysB_atom_ids.json"),
                outdir=job_context.prepare_dir,
                temperature_K=cfg.md_temperature_K,
            )
        finally:
            gen_restrn_logger.removeHandler(gen_restrn_handler)
            gen_restrn_handler.close()

        job_context.write_stage_done(stage)
