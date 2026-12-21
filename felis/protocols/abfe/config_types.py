# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from dataclasses import MISSING
from enum import Enum
import importlib
import math
from pathlib import Path
import tempfile

from felis.configs import IntegratorNameOption
from felis.configs import load_config
from felis.configs import MinimizeRelaxOption
from felis.protocols.abfe.toml_config import load_abfe_toml_file
from felis.protocols.abfe.toml_config import normalize_stage_name


ABFE_V2_BORESCH_SAMPLING_PROTOCOLS = (
    "hremd_same_temperature",
    "long_npt",
)


def _int_or_str(value):
    try:
        return int(value)
    except ValueError:
        return value


class ABStage(Enum):
    makebox = "makebox"
    boresch_em_v2 = "boresch_em_v2"
    boresch_npt_v2 = "boresch_npt_v2"
    boresch_post_process_v2 = "boresch_post_process_v2"
    sysA_em_v2 = "sysA_em_v2"
    sysA_opt_lambdas_v2 = "sysA_opt_lambdas_v2"
    sysA_v2 = "sysA_v2"
    sysB_em_v2 = "sysB_em_v2"
    sysB_opt_lambdas_v2 = "sysB_opt_lambdas_v2"
    sysB_v2 = "sysB_v2"
    post_analysis_v2 = "post_analysis_v2"

_ABStageExecutionRegistry = {}

_ABStageExecutionModuleByStage = {
    ABStage.makebox: "felis.protocols.abfe.stage_makebox",
    ABStage.boresch_em_v2: "felis.protocols.abfe_v2.stage_boresch",
    ABStage.boresch_post_process_v2: "felis.protocols.abfe_v2.stage_boresch",
    ABStage.boresch_npt_v2: "felis.protocols.abfe_v2.stage_boresch",
    ABStage.sysA_em_v2: "felis.protocols.abfe_v2.stage_sysA",
    ABStage.sysA_opt_lambdas_v2: "felis.protocols.abfe_v2.stage_sysA",
    ABStage.sysA_v2: "felis.protocols.abfe_v2.stage_sysA",
    ABStage.sysB_em_v2: "felis.protocols.abfe_v2.stage_sysB",
    ABStage.sysB_opt_lambdas_v2: "felis.protocols.abfe_v2.stage_sysB",
    ABStage.sysB_v2: "felis.protocols.abfe_v2.stage_sysB",
    ABStage.post_analysis_v2: "felis.protocols.abfe_v2.stage_post_analysis",
}


def ABStageExecutionRegister(stage: ABStage):

    def deco(cls):
        if stage in _ABStageExecutionRegistry:
            raise ValueError(f"ABStageExecution stage {stage.value} already registered")
        cls._stage = stage
        _ABStageExecutionRegistry[stage] = cls
        return cls

    return deco


class ABStageExecutionBase:
    _stage: ABStage

    @property
    def stage(self) -> ABStage:
        return self.__class__._stage

    @classmethod
    def create(cls, stage: ABStage, *args, **kwargs):
        if stage not in _ABStageExecutionRegistry:
            # Lazy import: registration happens on module import via decorator.
            module_name = _ABStageExecutionModuleByStage.get(stage)
            if module_name is not None:
                importlib.import_module(module_name)
        if stage not in _ABStageExecutionRegistry:
            raise KeyError(f"ABStageExecution stage {stage.value} not registered")
        impl = _ABStageExecutionRegistry[stage]
        return impl(*args, **kwargs)

    def __init__(self, **kwargs):
        self._planned_stages = kwargs.pop("planned_stages", None)
        self._job_context = kwargs.pop("job_context", None)
        if kwargs:
            raise TypeError(f"unexpected kwargs: {kwargs}")
        super().__init__()

    def exec(self):
        pass


@dataclass
class ABFEInputConfig:
    # Input / output & workflow control
    progro: str = None
    protop: str = None
    cofsdfs: list[str] = field(default_factory=list)
    cofitps: list[str] = field(default_factory=list)
    sdffile: str = None
    itpfile: str = None
    outdir: str = None
    tmpdir: str = None
    stages: list[str] = field(default_factory=lambda: ["all"])
    env_list: list[str] = field(default_factory=list)

    # TSS
    tss_enable: int = 0
    tss_sol_coord_invariant: int = 0
    tss_pro_coord_invariant: int = 1

    # System preparation / makebox
    water_model: str = "tip3p"
    pro_ionic_strength: float = 0.0
    sol_ionic_strength: float = 0.0
    solvent_ions: list[str] = field(default_factory=lambda: ["NA", "CL"])
    pro_box_padding_nm: float = 1.0
    sol_box_padding_nm: float = 1.2
    posres_k_kcal: float = 100.0
    posres_tol_angstrom: float = 0.5

    # Energy minimization / relaxation
    md_sol_em_version: int = MinimizeRelaxOption.heating.value
    md_pro_em_version: int = MinimizeRelaxOption.fire2.value
    md_em_nsnapshots: int = 20
    md_em_nstep_per_snapshot: int = 500

    # MD integrator & thermodynamic ensemble
    md_integrator_name: str = IntegratorNameOption.LangevinMiddleIntegrator.value
    md_integrator_dt_ps: float = 0.004
    md_integrator_hmr: float = 3.0
    md_integrator_constraint_tol: float = 1.0e-6
    md_integrator_friction_1_ps: float = 0.5
    md_temperature_K: float = 298.15
    md_pressure_bar: float = 1.01325
    md_npt: int = 1
    md_npt_mc_freq: int = 25
    md_random_seed: int = None

    # OpenMM platform, backend & nonbonded settings
    # Backend settings apply to protein-leg (sysB) HREMD/optimization and Boresch
    # NPT sampling, not ordinary preparation/minimization. Solvent-leg (sysA)
    # HREMD retains the OMM backend because small solvent boxes can violate
    # CuPO's minimum cell-list size.
    omm_platform: str = "CUDA"
    omm_precision: str = "mixed"
    perturb_nonbonded_backend: str = "cupo"
    perturb_nonbonded_lrc: bool = True
    dynamics_backend: str = "nvidia"
    omm_params_ecosystem: str = "gromacs"
    omm_tmp_directory: str = "/tmp"
    omm_resume: bool = True
    omm_nonbonded_cutoff_nm: float = 1.0
    omm_ewald_error_tolerance: float = 0.0005
    omm_dispersion_correction: bool = True
    omm_rigid_water: bool = True
    omm_softcore_alpha: float = 1.0

    # Boresch restraint sampling & force constants
    boresch_sampling_protocol: str = "hremd_same_temperature"
    md_boresch_nsnapshots: int = 300
    md_boresch_traj_interval: int = 2500
    boresch_n_states: int = 4
    boresch_discard_frames: int = 100
    k_r_a_dih: list[float] = field(default_factory=lambda: [2.0, 80.0, 80.0])

    # HREMD production & lambda schedules
    wat_lam_json: str = None
    pro_lam_json: str = None
    md_sol_nsnapshots: int = 10
    md_pro_nsnapshots: int = 10
    md_traj_interval: int = 125000
    md_checkpoint_interval: int = 125000
    md_exchange_interval: int = 100
    hremd_exchange_strategy: str = "neighbor"
    hremd_enable_profiling: bool = False

    # Optional lambda schedule optimization (sysA_opt_lambdas_v2 / sysB_opt_lambdas_v2)
    opt_lam_nsnapshots: int = 200
    opt_lam_traj_interval: int = 5000
    opt_lam_exchange_interval: int = 1000
    opt_lam_checkpoint_interval: int = 20000
    opt_lam_max_iter: int = 5
    opt_lam_eta: float = 0.5
    opt_lam_charge_k: float = 8.0
    opt_lam_charge_x0: float = 0.5
    opt_lam_vdw_k: float = 8.0
    opt_lam_vdw_x0: float = 0.5

    # RelocationMC water enhanced sampling (protein leg / sysB only).
    rmc_enable: bool = True
    rmc_use_omm_shadow_context: bool = True
    rmc_exchange_frequency: int = 1000
    rmc_num_candidate_sites: int = field(
        default=16384,
        metadata={
            "help": (
                "MTM proposal-pool size K passed directly as numCandidateSites; "
                "the default is K=16384 (no 60x multiplier)"
            )
        },
    )
    rmc_sphere_radius_offset_nm: float = 0.3
    rmc_sphere_radius_scale: float = 0.5
    rmc_sphere_radius_nm: float = None
    rmc_temperature_K: float = None
    rmc_random_seed: int = 20260829
    # Retained to parse existing configs; fixed MTM setup validates these fields.
    rmc_orientations_enabled: bool = True
    rmc_use_cavity_bias: bool = False
    rmc_exclude_alchemical_water: bool = True
    rmc_verbose_log: str = None

    # Per-stage overrides populated by hierarchical TOML configs (keyed by
    # ABStage.value). Excluded from flat CLI flags and equality checks.
    stage_overrides: dict[str, dict] = field(default_factory=dict, repr=False, compare=False)

    # e.g., "HDF5_USE_FILE_LOCKING": "FALSE"
    # https://github.com/choderalab/yank/issues/1256

    def update_by_dict(self, d: dict) -> None:
        for f in fields(ABFEInputConfig):
            if f.name == "stage_overrides":
                continue
            if f.name in d:
                if d[f.name] is not None:
                    setattr(self, f.name, d[f.name])
                    # Explicit CLI / dict overrides win over per-stage TOML settings.
                    for stage_map in self.stage_overrides.values():
                        stage_map.pop(f.name, None)

    def for_stage(self, stage: ABStage) -> "ABFEInputConfig":
        """Return an effective ABFEInputConfig view resolved for a single stage."""
        base_kwargs = {
            f.name: getattr(self, f.name)
            for f in fields(ABFEInputConfig)
            if f.name != "stage_overrides"
        }
        overrides = self.stage_overrides.get(stage.value, {})
        base_kwargs.update(overrides)
        if stage not in (ABStage.sysB_v2, ABStage.sysB_opt_lambdas_v2):
            # RelocationMC applies only to protein-leg HREMD / optimization.
            base_kwargs["rmc_enable"] = False
            base_kwargs["rmc_use_omm_shadow_context"] = False
        if (
            stage in (ABStage.sysA_v2, ABStage.sysA_opt_lambdas_v2)
            and "perturb_nonbonded_backend" not in overrides
        ):
            base_kwargs["perturb_nonbonded_backend"] = "omm"
        if (
            stage in (ABStage.boresch_em_v2, ABStage.sysA_em_v2, ABStage.sysB_em_v2)
            and "dynamics_backend" not in overrides
        ):
            em_key = "md_sol_em_version" if stage == ABStage.sysA_em_v2 else "md_pro_em_version"
            if MinimizeRelaxOption(base_kwargs[em_key]) in (
                MinimizeRelaxOption.brownian,
                MinimizeRelaxOption.fire2,
            ):
                base_kwargs["dynamics_backend"] = "openmm"
        return ABFEInputConfig(**base_kwargs)

    def hmr_tkv(self) -> str:
        if self.md_integrator_hmr is None:
            return "f:integrator.hmr:"
        return f"f:integrator.hmr:{self.md_integrator_hmr}"

    def dt_tkv(self) -> str:
        return f"f:integrator.dt_ps:{self.md_integrator_dt_ps}"

    def integrator_common_tkv(
        self,
        include_npt: bool = True,
        include_dt_hmr: bool = True,
    ) -> list[str]:
        """Return tkv flags configuring integrator and thermodynamic ensemble."""
        flags = [
            f"s:integrator.name:{self.md_integrator_name}",
            f"f:integrator.constraint_tol:{self.md_integrator_constraint_tol}",
            f"f:integrator.friction_1_ps:{self.md_integrator_friction_1_ps}",
            f"f:integrator.targetT_K:{self.md_temperature_K}",
            f"f:integrator.targetP_bar:{self.md_pressure_bar}",
            f"i:integrator.npt_mc_freq:{int(self.md_npt_mc_freq)}",
        ]
        if include_npt:
            flags.append(f"i:integrator.npt:{int(self.md_npt)}")
        else:
            flags.append("i:integrator.npt:0")
        if include_dt_hmr:
            flags.append(self.dt_tkv())
            flags.append(self.hmr_tkv())
        else:
            flags.append("f:integrator.dt_ps:0.002")
            flags.append("f:integrator.hmr:")
        if self.md_random_seed is not None:
            flags.append(f"i:integrator.randomseed:{int(self.md_random_seed)}")
        return flags

    def openmm_common_tkv(
        self,
        include_hremd: bool = True,
        checkpoint_interval: int = None,
        exchange_interval: int = None,
    ) -> list[str]:
        """Return tkv flags configuring OpenMM platform, nonbonded, and HREMD runtime."""
        flags = [
            f"s:openmm.platform:{self.omm_platform}",
            f"s:openmm.precision:{self.omm_precision}",
            f"s:openmm.params_ecosystem:{self.omm_params_ecosystem}",
            f"f:openmm.nonbonded_cutoff_nm:{self.omm_nonbonded_cutoff_nm}",
            f"f:openmm.ewald_error_tolerance:{self.omm_ewald_error_tolerance}",
            f"i:openmm.dispersion_correction:{int(bool(self.omm_dispersion_correction))}",
            f"i:openmm.rigid_water:{int(bool(self.omm_rigid_water))}",
            f"f:openmm.softcore_alpha:{self.omm_softcore_alpha}",
        ]
        if include_hremd:
            chk = self.md_checkpoint_interval if checkpoint_interval is None else checkpoint_interval
            exch = self.md_exchange_interval if exchange_interval is None else exchange_interval
            flags.extend([
                f"i:openmm.checkpoint_interval:{int(chk)}",
                f"i:openmm.exchange_interval:{int(exch)}",
                f"s:openmm.tmp_directory:{self.omm_tmp_directory}",
                f"i:openmm.resume:{int(bool(self.omm_resume))}",
                f"s:openmm.exchange_strategy:{self.hremd_exchange_strategy}",
                f"i:openmm.enable_profiling:{int(bool(self.hremd_enable_profiling))}",
            ])
        return flags

    def validate_backend_settings(self) -> None:
        if self.perturb_nonbonded_backend not in ("omm", "cupo"):
            raise ValueError("perturb_nonbonded_backend must be 'omm' or 'cupo'")
        if self.dynamics_backend not in ("openmm", "nvidia"):
            raise ValueError("dynamics_backend must be 'openmm' or 'nvidia'")
        for key in ("perturb_nonbonded_lrc", "rmc_enable", "rmc_use_omm_shadow_context"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if self.omm_platform not in ("CUDA", "CPU", "Reference"):
            raise ValueError(
                f"omm_platform must be one of ('CUDA', 'CPU', 'Reference'); got {self.omm_platform!r}"
            )
        if self.omm_precision not in ("mixed", "double"):
            raise ValueError(f"omm_precision must be 'mixed' or 'double'; got {self.omm_precision!r}")
        if self.perturb_nonbonded_backend == "cupo" and (self.omm_platform != "CUDA" or self.omm_precision != "mixed"):
            raise ValueError("CuPO Perturb backend requires CUDA platform with mixed precision")
        if self.dynamics_backend == "nvidia" and (self.omm_platform != "CUDA" or self.omm_precision != "mixed"):
            raise ValueError("NVIDIA dynamics require CUDA platform with mixed precision")
        if self.rmc_use_omm_shadow_context and (not self.rmc_enable or self.perturb_nonbonded_backend != "cupo"):
            raise ValueError("rmc_use_omm_shadow_context requires rmc_enable and the cupo backend")
        if self.rmc_enable and self.perturb_nonbonded_backend == "cupo" and not self.rmc_use_omm_shadow_context:
            raise ValueError("CuPO with RMC requires explicit rmc_use_omm_shadow_context=true")
        if self.rmc_enable and self.rmc_temperature_K is not None:
            if self.rmc_temperature_K <= 0.0:
                raise ValueError("rmc_temperature_K must be positive")
            if not math.isclose(
                float(self.rmc_temperature_K),
                float(self.md_temperature_K),
                rel_tol=0.0,
                abs_tol=1.0e-9,
            ):
                raise ValueError(
                    "rmc_temperature_K must match md_temperature_K when rmc_enable=True "
                    "to preserve equilibrium sampling"
                )

    def relaxation_dynamics_tkv(self, em_version: int) -> list[str]:
        """Return dynamics_backend tkv flag for vanilla relaxation/EM stages.

        Brownian (3) and FIRE2 (4) use OpenMM-only minimizer integrators and
        always run with dynamics_backend='openmm'; LangevinMiddle-based
        relaxation modes (none/l_bfgs/heating) honor dynamics_backend.
        """
        em_opt = MinimizeRelaxOption(em_version)
        if em_opt in (MinimizeRelaxOption.brownian, MinimizeRelaxOption.fire2):
            return ["s:openmm.dynamics_backend:openmm"]
        if self.dynamics_backend not in ("openmm", "nvidia"):
            raise ValueError("dynamics_backend must be 'openmm' or 'nvidia'")
        if self.dynamics_backend == "nvidia" and (self.omm_platform != "CUDA" or self.omm_precision != "mixed"):
            raise ValueError("NVIDIA dynamics require CUDA platform with mixed precision")
        return [f"s:openmm.dynamics_backend:{self.dynamics_backend}"]

    def backend_tkv(self, *, perturb_nonbonded_backend: str | None = None) -> list[str]:
        """Arguments for Perturb sampling stages (before --rextkv).

        Platform and precision are emitted once by openmm_common_tkv();
        validate_backend_settings() ensures CUDA/mixed whenever CuPO or
        NVIDIA dynamics are enabled.
        """
        self.validate_backend_settings()
        backend = self.perturb_nonbonded_backend if perturb_nonbonded_backend is None else perturb_nonbonded_backend
        if backend not in ("omm", "cupo"):
            raise ValueError("perturb_nonbonded_backend must be 'omm' or 'cupo'")
        return [
            "s:openmm.nonbonded_backend:openmm",
            f"s:openmm.perturb_nonbonded_backend:{backend}",
            f"b:openmm.perturb_nonbonded_lrc:{str(self.perturb_nonbonded_lrc).lower()}",
            f"s:openmm.dynamics_backend:{self.dynamics_backend}",
        ]

    def relocation_mc_tkv(self) -> list[str]:
        """Return tkv flags configuring RelocationMC for the protein leg (sysB).

        Returns an empty list when RelocationMC is disabled so non-RMC runs
        rely on the low-level ``GKRelocationMC.enable = False`` default.
        """
        self.validate_backend_settings()
        if not self.rmc_enable:
            return []
        assert self.rmc_orientations_enabled, "rmc_orientations_enabled must be true for MTM"
        assert not self.rmc_use_cavity_bias, "rmc_use_cavity_bias must be false for MTM"
        assert self.rmc_exclude_alchemical_water, "rmc_exclude_alchemical_water must be true"
        flags = [
            "i:relocation_mc.enable:1",
            f"b:relocation_mc.use_omm_shadow_context:{str(self.rmc_use_omm_shadow_context).lower()}",
            f"i:relocation_mc.exchange_frequency:{int(self.rmc_exchange_frequency)}",
            f"i:relocation_mc.num_candidate_sites:{int(self.rmc_num_candidate_sites)}",
            f"f:relocation_mc.sphere_radius_offset_nm:{float(self.rmc_sphere_radius_offset_nm)}",
            f"f:relocation_mc.sphere_radius_scale:{float(self.rmc_sphere_radius_scale)}",
            f"i:relocation_mc.random_seed:{int(self.rmc_random_seed)}",
        ]
        if self.rmc_sphere_radius_nm is not None:
            flags.append(f"f:relocation_mc.sphere_radius_nm:{float(self.rmc_sphere_radius_nm)}")
        if self.rmc_temperature_K is not None:
            flags.append(f"f:relocation_mc.temperature_K:{float(self.rmc_temperature_K)}")
        if self.rmc_verbose_log is not None:
            flags.append(f"s:relocation_mc.verbose_log:{self.rmc_verbose_log}")
        return flags

    def check(self):
        if not self.stage_overrides:
            self.validate_backend_settings()
        else:
            if self.omm_platform not in ("CUDA", "CPU", "Reference"):
                raise ValueError(
                    f"omm_platform must be one of ('CUDA', 'CPU', 'Reference'); got {self.omm_platform!r}"
                )
            if self.omm_precision not in ("mixed", "double"):
                raise ValueError(f"omm_precision must be 'mixed' or 'double'; got {self.omm_precision!r}")

        def _make_abs(x):
            if x is None:
                return None
            return str(Path(x).absolute())

        self.progro = _make_abs(self.progro)
        self.protop = _make_abs(self.protop)
        if self.cofsdfs is None:
            self.cofsdfs = []
        if self.cofitps is None:
            self.cofitps = []
        self.cofsdfs = [_make_abs(x) for x in self.cofsdfs]
        self.cofitps = [_make_abs(x) for x in self.cofitps]
        assert len(self.cofsdfs) == len(self.cofitps)
        self.sdffile = _make_abs(self.sdffile)
        self.itpfile = _make_abs(self.itpfile)
        self.wat_lam_json = _make_abs(self.wat_lam_json)
        self.pro_lam_json = _make_abs(self.pro_lam_json)
        self.outdir = _make_abs(self.outdir)
        if self.stages is None:
            self.stages = ["all"]
        self.stages = [normalize_stage_name(s) for s in self.stages]
        valid_stage_names = {"all", *(st.value for st in ABStage)}
        for stage_name in self.stages:
            if stage_name not in valid_stage_names:
                raise ValueError(f"Unknown stage name {stage_name!r} in stages")
        if not isinstance(self.water_model, str):
            raise ValueError("water_model must be a string")
        self.water_model = self.water_model.strip().lower()
        if self.water_model not in ("tip3p", "opc3"):
            raise ValueError(
                f"water_model must be one of ('tip3p', 'opc3'); got {self.water_model!r}"
            )
        if self.pro_ionic_strength < 0.0:
            raise ValueError("pro_ionic_strength must be non-negative")
        if self.sol_ionic_strength < 0.0:
            raise ValueError("sol_ionic_strength must be non-negative")
        if self.solvent_ions is None:
            self.solvent_ions = ["NA", "CL"]
        if not self.solvent_ions or not all(isinstance(ion, str) and ion.strip() for ion in self.solvent_ions):
            raise ValueError("solvent_ions must be a non-empty list of ion residue names")
        if self.pro_box_padding_nm <= 0.0:
            raise ValueError("pro_box_padding_nm must be positive")
        if self.sol_box_padding_nm <= 0.0:
            raise ValueError("sol_box_padding_nm must be positive")
        if self.posres_k_kcal < 0.0:
            raise ValueError("posres_k_kcal must be non-negative")
        if self.posres_tol_angstrom < 0.0:
            raise ValueError("posres_tol_angstrom must be non-negative")
        if self.outdir is None:
            user_home_dir = str(Path.home())
            self.outdir = tempfile.mkdtemp(dir=user_home_dir)
        else:
            Path(self.outdir).mkdir(parents=True, exist_ok=True)
        # if tmpdir is not set, tmpdir is set to outdir; otherwise, use a tmp path
        if self.tmpdir is None:
            self.tmpdir = self.outdir
        else:
            user_home_dir = str(Path.home())
            self.tmpdir = tempfile.mkdtemp(dir=user_home_dir)
        if self.md_checkpoint_interval is None:
            self.md_checkpoint_interval = 125000
        if self.md_sol_nsnapshots <= 0:
            raise ValueError("md_sol_nsnapshots must be positive")
        if self.md_pro_nsnapshots <= 0:
            raise ValueError("md_pro_nsnapshots must be positive")
        if self.md_exchange_interval <= 0:
            raise ValueError("md_exchange_interval must be positive")
        if self.md_traj_interval % self.md_exchange_interval != 0:
            raise ValueError("md_traj_interval must be a multiple of md_exchange_interval")
        if self.md_checkpoint_interval % self.md_exchange_interval != 0:
            raise ValueError("md_checkpoint_interval must be a multiple of md_exchange_interval")
        if self.md_checkpoint_interval < self.md_traj_interval:
            raise ValueError("md_checkpoint_interval must be >= md_traj_interval")
        if self.tss_enable and self.md_checkpoint_interval % self.md_traj_interval != 0:
            raise ValueError("md_checkpoint_interval must be a multiple of md_traj_interval when TSS is enabled")
        if self.hremd_exchange_strategy not in ("neighbor",):
            raise ValueError(
                f"hremd_exchange_strategy must be 'neighbor'; got {self.hremd_exchange_strategy!r}"
            )
        self.md_sol_em_version = MinimizeRelaxOption(self.md_sol_em_version).value
        self.md_pro_em_version = MinimizeRelaxOption(self.md_pro_em_version).value
        if self.md_em_nsnapshots <= 0:
            raise ValueError("md_em_nsnapshots must be positive")
        if self.md_em_nstep_per_snapshot <= 0:
            raise ValueError("md_em_nstep_per_snapshot must be positive")
        self.md_integrator_name = IntegratorNameOption(self.md_integrator_name).value
        if self.md_integrator_name != IntegratorNameOption.LangevinMiddleIntegrator.value:
            raise ValueError(
                "Production MD requires md_integrator_name='LangevinMiddleIntegrator'; "
                "use md_sol_em_version / md_pro_em_version for Brownian or FIRE2 relaxation"
            )
        if self.md_integrator_dt_ps <= 0.0:
            raise ValueError("md_integrator_dt_ps must be positive")
        if self.md_integrator_hmr is not None and self.md_integrator_hmr <= 0.0:
            raise ValueError("md_integrator_hmr must be positive")
        if self.md_integrator_constraint_tol <= 0.0:
            raise ValueError("md_integrator_constraint_tol must be positive")
        if self.md_integrator_friction_1_ps < 0.0:
            raise ValueError("md_integrator_friction_1_ps must be non-negative")
        if self.md_temperature_K <= 0.0:
            raise ValueError("md_temperature_K must be positive")
        if self.md_pressure_bar <= 0.0:
            raise ValueError("md_pressure_bar must be positive")
        if self.md_npt not in (0, 1):
            raise ValueError("md_npt must be 0 or 1")
        self.md_npt = int(self.md_npt)
        if self.md_npt_mc_freq <= 0:
            raise ValueError("md_npt_mc_freq must be positive")
        if self.md_random_seed is not None and self.md_random_seed < 0:
            raise ValueError("md_random_seed must be non-negative")
        if self.omm_platform not in ("CUDA", "CPU", "Reference"):
            raise ValueError(
                f"omm_platform must be one of ('CUDA', 'CPU', 'Reference'); got {self.omm_platform!r}"
            )
        if self.omm_platform == "CUDA" and self.omm_precision not in ("mixed", "double"):
            raise ValueError(
                f"omm_precision must be one of ('mixed', 'double') for CUDA; got {self.omm_precision!r}"
            )
        if self.omm_params_ecosystem not in ("gromacs",):
            raise ValueError(
                f"omm_params_ecosystem must be 'gromacs'; got {self.omm_params_ecosystem!r}"
            )
        if self.omm_nonbonded_cutoff_nm <= 0.0:
            raise ValueError("omm_nonbonded_cutoff_nm must be positive")
        if self.omm_ewald_error_tolerance <= 0.0:
            raise ValueError("omm_ewald_error_tolerance must be positive")
        if self.omm_softcore_alpha < 0.0:
            raise ValueError("omm_softcore_alpha must be non-negative")
        if self.boresch_sampling_protocol not in ABFE_V2_BORESCH_SAMPLING_PROTOCOLS:
            raise ValueError(
                "boresch_sampling_protocol must be one of "
                f"{ABFE_V2_BORESCH_SAMPLING_PROTOCOLS}; got {self.boresch_sampling_protocol}"
            )
        if self.md_boresch_nsnapshots <= 0:
            raise ValueError("md_boresch_nsnapshots must be positive")
        if self.md_boresch_traj_interval <= 0:
            raise ValueError("md_boresch_traj_interval must be positive")
        if self.boresch_n_states <= 0:
            raise ValueError("boresch_n_states must be positive")
        if self.boresch_discard_frames < 0:
            raise ValueError("boresch_discard_frames must be non-negative")
        if self.boresch_sampling_protocol == "hremd_same_temperature":
            if self.md_boresch_traj_interval % self.md_exchange_interval != 0:
                raise ValueError(
                    "md_boresch_traj_interval must be a multiple of md_exchange_interval"
                )
            if self.md_checkpoint_interval < self.md_boresch_traj_interval:
                raise ValueError(
                    "md_checkpoint_interval must be >= md_boresch_traj_interval"
                )
        if self.k_r_a_dih is None:
            self.k_r_a_dih = [2.0, 80.0, 80.0]
        if len(self.k_r_a_dih) != 3:
            raise ValueError("k_r_a_dih must contain exactly 3 values [k_r, k_angle, k_dihedral]")
        if self.opt_lam_nsnapshots <= 0:
            raise ValueError("opt_lam_nsnapshots must be positive")
        if self.opt_lam_traj_interval <= 0:
            raise ValueError("opt_lam_traj_interval must be positive")
        if self.opt_lam_exchange_interval <= 0:
            raise ValueError("opt_lam_exchange_interval must be positive")
        if self.opt_lam_checkpoint_interval <= 0:
            raise ValueError("opt_lam_checkpoint_interval must be positive")
        if self.opt_lam_traj_interval % self.opt_lam_exchange_interval != 0:
            raise ValueError("opt_lam_traj_interval must be a multiple of opt_lam_exchange_interval")
        if self.opt_lam_checkpoint_interval % self.opt_lam_exchange_interval != 0:
            raise ValueError("opt_lam_checkpoint_interval must be a multiple of opt_lam_exchange_interval")
        if self.opt_lam_checkpoint_interval < self.opt_lam_traj_interval:
            raise ValueError("opt_lam_checkpoint_interval must be >= opt_lam_traj_interval")
        if self.opt_lam_max_iter <= 0:
            raise ValueError("opt_lam_max_iter must be positive")
        if not (0.0 < self.opt_lam_eta <= 1.0):
            raise ValueError("opt_lam_eta must be in (0, 1]")
        if self.opt_lam_charge_k <= 0.0:
            raise ValueError("opt_lam_charge_k must be positive")
        if not (0.0 < self.opt_lam_charge_x0 < 1.0):
            raise ValueError("opt_lam_charge_x0 must be in (0, 1)")
        if self.opt_lam_vdw_k <= 0.0:
            raise ValueError("opt_lam_vdw_k must be positive")
        if not (0.0 < self.opt_lam_vdw_x0 < 1.0):
            raise ValueError("opt_lam_vdw_x0 must be in (0, 1)")
        if self.rmc_temperature_K is not None and self.rmc_temperature_K <= 0.0:
            raise ValueError("rmc_temperature_K must be positive")
        if self.env_list is None:
            self.env_list = []
        for envstr in self.env_list:
            assert ":" in envstr, f"envstr {envstr} should be in the format of 'env:value'"
        self._validate_stage_overrides(_make_abs)

    def _validate_simulation_fields(self, *, require_langevin_middle: bool) -> None:
        if self.omm_platform not in ("CUDA", "CPU", "Reference"):
            raise ValueError(
                f"omm_platform must be one of ('CUDA', 'CPU', 'Reference'); got {self.omm_platform!r}"
            )
        if self.omm_precision not in ("mixed", "double"):
            raise ValueError(f"omm_precision must be 'mixed' or 'double'; got {self.omm_precision!r}")
        if self.omm_params_ecosystem not in ("gromacs",):
            raise ValueError(
                f"omm_params_ecosystem must be 'gromacs'; got {self.omm_params_ecosystem!r}"
            )
        if self.omm_nonbonded_cutoff_nm <= 0.0:
            raise ValueError("omm_nonbonded_cutoff_nm must be positive")
        if self.omm_ewald_error_tolerance <= 0.0:
            raise ValueError("omm_ewald_error_tolerance must be positive")
        if type(self.omm_rigid_water) is not bool:
            raise ValueError("omm_rigid_water must be a boolean")
        integrator_opt = IntegratorNameOption(self.md_integrator_name)
        if require_langevin_middle and integrator_opt != IntegratorNameOption.LangevinMiddleIntegrator:
            raise ValueError(
                "Production MD requires md_integrator_name='LangevinMiddleIntegrator'; "
                "BrownianIntegrator and FIRE2 are restricted to minimization/relaxation "
                "(md_sol_em_version / md_pro_em_version)"
            )
        if self.md_integrator_constraint_tol <= 0.0:
            raise ValueError("md_integrator_constraint_tol must be positive")
        if self.md_integrator_friction_1_ps < 0.0:
            raise ValueError("md_integrator_friction_1_ps must be non-negative")
        if self.md_temperature_K <= 0.0:
            raise ValueError("md_temperature_K must be positive")
        if self.md_random_seed is not None and self.md_random_seed < 0:
            raise ValueError("md_random_seed must be non-negative")

    def _validate_stage_overrides(self, make_abs) -> None:
        if not self.stage_overrides:
            return
        if "all" in self.stages:
            stages_to_check = [
                ABStage.makebox,
                ABStage.boresch_em_v2,
                ABStage.boresch_npt_v2,
                ABStage.boresch_post_process_v2,
                ABStage.sysA_em_v2,
                ABStage.sysA_v2,
                ABStage.sysB_em_v2,
                ABStage.sysB_v2,
                ABStage.post_analysis_v2,
            ]
        else:
            stages_to_check = [ABStage(s) for s in self.stages]
        seen = {s.value for s in stages_to_check}
        for stage_value in self.stage_overrides:
            if stage_value not in seen:
                stages_to_check.append(ABStage(stage_value))
                seen.add(stage_value)
        for stage in stages_to_check:
            stage_value = stage.value
            overrides = self.stage_overrides.get(stage_value, {})
            for path_key in ("wat_lam_json", "pro_lam_json"):
                if path_key in overrides:
                    overrides[path_key] = make_abs(overrides[path_key])
            for em_key in ("md_sol_em_version", "md_pro_em_version"):
                if em_key in overrides:
                    overrides[em_key] = MinimizeRelaxOption(overrides[em_key]).value
            if stage in (ABStage.sysA_v2, ABStage.sysA_opt_lambdas_v2):
                if overrides.get("perturb_nonbonded_backend") == "cupo":
                    raise ValueError(
                        f"Stage {stage.value} requires perturb_backend='omm' because "
                        "small solvent boxes can violate CuPO cell-list limits"
                    )
            if stage in (ABStage.boresch_em_v2, ABStage.sysA_em_v2, ABStage.sysB_em_v2):
                em_key = "md_sol_em_version" if stage == ABStage.sysA_em_v2 else "md_pro_em_version"
                stage_cfg = self.for_stage(stage)
                em_opt = MinimizeRelaxOption(getattr(stage_cfg, em_key))
                stage_cfg._validate_simulation_fields(
                    require_langevin_middle=(em_opt == MinimizeRelaxOption.none),
                )
                if overrides.get("dynamics_backend") == "nvidia" and em_opt in (
                    MinimizeRelaxOption.brownian,
                    MinimizeRelaxOption.fire2,
                ):
                    raise ValueError(
                        f"Stage {stage.value} uses {em_opt.name} relaxation which requires "
                        "dynamics_backend='openmm'"
                    )
                if (
                    stage_cfg.dynamics_backend == "nvidia"
                    and em_opt not in (MinimizeRelaxOption.brownian, MinimizeRelaxOption.fire2)
                    and IntegratorNameOption(stage_cfg.md_integrator_name)
                    != IntegratorNameOption.LangevinMiddleIntegrator
                ):
                    raise ValueError("NVIDIA dynamics currently require LangevinMiddleIntegrator")
                if stage_cfg.md_em_nsnapshots <= 0:
                    raise ValueError("md_em_nsnapshots must be positive")
                if stage_cfg.md_em_nstep_per_snapshot <= 0:
                    raise ValueError("md_em_nstep_per_snapshot must be positive")
                stage_cfg.relaxation_dynamics_tkv(em_opt.value)
                continue
            if stage in (
                ABStage.boresch_npt_v2,
                ABStage.sysA_v2,
                ABStage.sysA_opt_lambdas_v2,
                ABStage.sysB_v2,
                ABStage.sysB_opt_lambdas_v2,
            ):
                stage_cfg = self.for_stage(stage)
                stage_cfg._validate_simulation_fields(require_langevin_middle=True)
                stage_cfg.validate_backend_settings()
                if stage_cfg.md_integrator_dt_ps <= 0.0:
                    raise ValueError("md_integrator_dt_ps must be positive")
                if stage_cfg.md_integrator_hmr is not None and stage_cfg.md_integrator_hmr <= 0.0:
                    raise ValueError("md_integrator_hmr must be positive")
                if stage_cfg.md_npt not in (0, 1):
                    raise ValueError("md_npt must be 0 or 1")
                if stage_cfg.md_pressure_bar <= 0.0:
                    raise ValueError("md_pressure_bar must be positive")
                if stage_cfg.md_npt_mc_freq <= 0:
                    raise ValueError("md_npt_mc_freq must be positive")
                if stage_cfg.omm_softcore_alpha < 0.0:
                    raise ValueError("omm_softcore_alpha must be non-negative")
                if stage_cfg.hremd_exchange_strategy not in ("neighbor",):
                    raise ValueError(
                        f"hremd_exchange_strategy must be 'neighbor'; got {stage_cfg.hremd_exchange_strategy!r}"
                    )
                if stage == ABStage.boresch_npt_v2:
                    if stage_cfg.boresch_sampling_protocol not in ABFE_V2_BORESCH_SAMPLING_PROTOCOLS:
                        raise ValueError(
                            f"boresch_sampling_protocol must be one of {ABFE_V2_BORESCH_SAMPLING_PROTOCOLS}"
                        )
                    if stage_cfg.md_boresch_nsnapshots <= 0:
                        raise ValueError("md_boresch_nsnapshots must be positive")
                    if stage_cfg.md_boresch_traj_interval <= 0:
                        raise ValueError("md_boresch_traj_interval must be positive")
                    if stage_cfg.boresch_n_states <= 0:
                        raise ValueError("boresch_n_states must be positive")
                    if stage_cfg.boresch_discard_frames < 0:
                        raise ValueError("boresch_discard_frames must be non-negative")
                    if stage_cfg.boresch_sampling_protocol == "hremd_same_temperature":
                        if stage_cfg.md_boresch_traj_interval % stage_cfg.md_exchange_interval != 0:
                            raise ValueError("boresch steps_per_snapshot must be a multiple of exchange_interval_steps")
                        if stage_cfg.md_checkpoint_interval % stage_cfg.md_exchange_interval != 0:
                            raise ValueError("boresch checkpoint_interval_steps must be a multiple of exchange_interval_steps")
                        if stage_cfg.md_checkpoint_interval < stage_cfg.md_boresch_traj_interval:
                            raise ValueError("boresch checkpoint_interval_steps must be >= steps_per_snapshot")
                elif stage in (ABStage.sysA_v2, ABStage.sysB_v2):
                    nsnap = stage_cfg.md_sol_nsnapshots if stage == ABStage.sysA_v2 else stage_cfg.md_pro_nsnapshots
                    if nsnap <= 0:
                        raise ValueError(f"{stage.value} snapshot_count must be positive")
                    if stage_cfg.md_exchange_interval <= 0:
                        raise ValueError("md_exchange_interval must be positive")
                    if stage_cfg.md_traj_interval % stage_cfg.md_exchange_interval != 0:
                        raise ValueError("md_traj_interval must be a multiple of md_exchange_interval")
                    if stage_cfg.md_checkpoint_interval % stage_cfg.md_exchange_interval != 0:
                        raise ValueError("md_checkpoint_interval must be a multiple of md_exchange_interval")
                    if stage_cfg.md_checkpoint_interval < stage_cfg.md_traj_interval:
                        raise ValueError("md_checkpoint_interval must be >= md_traj_interval")
                elif stage in (ABStage.sysA_opt_lambdas_v2, ABStage.sysB_opt_lambdas_v2):
                    if stage_cfg.opt_lam_nsnapshots <= 0:
                        raise ValueError("opt_lam_nsnapshots must be positive")
                    if stage_cfg.opt_lam_traj_interval <= 0 or stage_cfg.opt_lam_exchange_interval <= 0:
                        raise ValueError("opt_lam intervals must be positive")
                    if stage_cfg.opt_lam_traj_interval % stage_cfg.opt_lam_exchange_interval != 0:
                        raise ValueError("opt_lam_traj_interval must be a multiple of opt_lam_exchange_interval")
                    if stage_cfg.opt_lam_checkpoint_interval % stage_cfg.opt_lam_exchange_interval != 0:
                        raise ValueError("opt_lam_checkpoint_interval must be a multiple of opt_lam_exchange_interval")
                    if stage_cfg.opt_lam_checkpoint_interval < stage_cfg.opt_lam_traj_interval:
                        raise ValueError("opt_lam_checkpoint_interval must be >= opt_lam_traj_interval")
                    if stage_cfg.opt_lam_max_iter <= 0:
                        raise ValueError("opt_lam_max_iter must be positive")
                    if not (0.0 < stage_cfg.opt_lam_eta <= 1.0):
                        raise ValueError("opt_lam_eta must be in (0, 1]")
                    if stage_cfg.opt_lam_charge_k <= 0.0 or stage_cfg.opt_lam_vdw_k <= 0.0:
                        raise ValueError("opt_lam sigmoid steepness must be positive")
                    if not (0.0 < stage_cfg.opt_lam_charge_x0 < 1.0) or not (0.0 < stage_cfg.opt_lam_vdw_x0 < 1.0):
                        raise ValueError("opt_lam sigmoid midpoint must be in (0, 1)")

    @classmethod
    def from_file(cls, path: str):
        if path is None:
            return cls()
        if str(path).lower().endswith(".toml"):
            flat_fields, stage_overrides = load_abfe_toml_file(path)
            return cls(**flat_fields, stage_overrides=stage_overrides)
        with open(path) as f:
            d = load_config(f)
        known_fields = {f.name for f in fields(cls) if f.name != "stage_overrides"}
        for k in d.keys():
            if k not in known_fields:
                raise ValueError(f"Unknown key {k} in config file {path}")
        d = {k: v for k, v in d.items() if k in known_fields}
        return cls(**d)

    @classmethod
    def get_list_of_field_type_default_help_tuples(cls) -> list:
        for f in fields(cls):
            if f.name == "stage_overrides":
                continue
            h = f.metadata.get("help", f.name)
            typ = f.type
            if f.name in ("md_pro_em_version", "md_sol_em_version"):
                typ = _int_or_str
            default = f.default if f.default is not MISSING else f.default_factory()
            yield (f.name, typ, default, h)
