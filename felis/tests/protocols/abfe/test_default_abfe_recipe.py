# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Tests for recipes/default_abfe.yaml and full ABFE parameter wiring."""

from dataclasses import fields
import json
from pathlib import Path
import sys
import types

import pytest
import yaml

from felis.app.abfe.__main__ import _build_parser
from felis.configs import GlobalKeys
from felis.protocols.abfe import main_fe_restraints
from felis.protocols.abfe import stage_makebox
from felis.protocols.abfe.config_types import ABFEInputConfig
from felis.protocols.abfe.config_types import ABStage
from felis.protocols.abfe.config_types import ABStageExecutionBase
from felis.protocols.abfe.job_context import JobContext
from felis.protocols.dyn import hremd
from felis.protocols.dyn import main_replica_exchange_v2


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RECIPE_PATH = REPO_ROOT / "recipes" / "default_abfe.yaml"
OPENMM_NATIVE_RECIPE_PATH = REPO_ROOT / "recipes" / "openmm_native_abfe.yaml"
DEFAULT_TOML_RECIPE_PATH = REPO_ROOT / "recipes" / "default_abfe.toml"
OPENMM_NATIVE_TOML_RECIPE_PATH = REPO_ROOT / "recipes" / "openmm_native_abfe.toml"
EXAMPLE_CFG_PATH = REPO_ROOT / "examples" / "abfe" / "abfecfg.yaml"


# ---------------------------------------------------------------------------
# 1. Default recipe YAML completeness, ASCII check, and exact default parity
# ---------------------------------------------------------------------------


def test_default_recipe_yaml_exists_and_is_pure_ascii():
    assert DEFAULT_RECIPE_PATH.is_file(), f"Missing default recipe: {DEFAULT_RECIPE_PATH}"
    raw_text = DEFAULT_RECIPE_PATH.read_text(encoding="utf-8")
    non_ascii = [ch for ch in raw_text if ord(ch) > 127]
    assert not non_ascii, f"Found non-ASCII characters in {DEFAULT_RECIPE_PATH}: {non_ascii[:10]}"


def test_default_recipe_covers_every_abfe_input_config_field_with_exact_defaults(tmp_path):
    with open(DEFAULT_RECIPE_PATH) as fh:
        raw_yaml = yaml.safe_load(fh)

    expected_fields = {f.name for f in fields(ABFEInputConfig) if f.name != "stage_overrides"}
    assert set(raw_yaml.keys()) == expected_fields

    loaded = ABFEInputConfig.from_file(str(DEFAULT_RECIPE_PATH))
    default_cfg = ABFEInputConfig()
    assert loaded == default_cfg

    loaded.outdir = str(tmp_path / "recipe_out")
    loaded.check()
    assert loaded.water_model == "tip3p"
    assert loaded.solvent_ions == ["NA", "CL"]
    assert loaded.k_r_a_dih == [2.0, 80.0, 80.0]
    assert loaded.stages == ["all"]
    assert loaded.md_integrator_hmr == 3.0
    assert loaded.md_integrator_constraint_tol == 1e-6
    assert loaded.md_exchange_interval == 100
    assert loaded.perturb_nonbonded_backend == "cupo"
    assert loaded.perturb_nonbonded_lrc is True
    assert loaded.dynamics_backend == "nvidia"
    assert loaded.rmc_enable is True
    assert loaded.rmc_use_omm_shadow_context is True


def test_example_abfecfg_backward_compatibility():
    assert EXAMPLE_CFG_PATH.is_file(), f"Missing example config: {EXAMPLE_CFG_PATH}"
    example_cfg = ABFEInputConfig.from_file(str(EXAMPLE_CFG_PATH))
    default_cfg = ABFEInputConfig()

    overridden = {"progro", "protop", "sdffile", "itpfile", "stages", "outdir"}
    assert example_cfg.rmc_enable is True
    assert default_cfg.rmc_enable is True
    assert example_cfg.md_exchange_interval == 100
    for f in fields(ABFEInputConfig):
        if f.name in overridden:
            continue
        assert getattr(example_cfg, f.name) == getattr(default_cfg, f.name), (
            f"Omitted field {f.name} drifted from default"
        )


def test_global_keys_defaults_match_default_recipe_yaml():
    with open(DEFAULT_RECIPE_PATH) as fh:
        recipe = yaml.safe_load(fh)
    gk = GlobalKeys()
    expected_pairs = [
        (gk.integrator.name, recipe["md_integrator_name"]),
        (gk.integrator.dt_ps, recipe["md_integrator_dt_ps"]),
        (gk.integrator.constraint_tol, recipe["md_integrator_constraint_tol"]),
        (gk.integrator.friction_1_ps, recipe["md_integrator_friction_1_ps"]),
        (gk.integrator.nstep_per_snapshot, recipe["md_traj_interval"]),
        (gk.integrator.nsnapshots, recipe["md_sol_nsnapshots"]),
        (gk.integrator.nsnapshots, recipe["md_pro_nsnapshots"]),
        (gk.integrator.targetT_K, recipe["md_temperature_K"]),
        (gk.integrator.targetP_bar, recipe["md_pressure_bar"]),
        (gk.integrator.npt, recipe["md_npt"]),
        (gk.integrator.npt_mc_freq, recipe["md_npt_mc_freq"]),
        (gk.integrator.hmr, recipe["md_integrator_hmr"]),
        (gk.posres.k_kcal, recipe["posres_k_kcal"]),
        (gk.posres.tol_angstrom, recipe["posres_tol_angstrom"]),
        (gk.openmm.platform, recipe["omm_platform"]),
        (gk.openmm.precision, recipe["omm_precision"]),
        (gk.openmm.perturb_nonbonded_lrc, recipe["perturb_nonbonded_lrc"]),
        (gk.openmm.params_ecosystem, recipe["omm_params_ecosystem"]),
        (gk.openmm.checkpoint_interval, recipe["md_checkpoint_interval"]),
        (gk.openmm.exchange_interval, recipe["md_exchange_interval"]),
        (gk.openmm.tmp_directory, recipe["omm_tmp_directory"]),
        (gk.openmm.resume, recipe["omm_resume"]),
        (gk.openmm.nonbonded_cutoff_nm, recipe["omm_nonbonded_cutoff_nm"]),
        (gk.openmm.ewald_error_tolerance, recipe["omm_ewald_error_tolerance"]),
        (gk.openmm.dispersion_correction, recipe["omm_dispersion_correction"]),
        (gk.openmm.rigid_water, recipe["omm_rigid_water"]),
        (gk.openmm.softcore_alpha, recipe["omm_softcore_alpha"]),
        (gk.openmm.exchange_strategy, recipe["hremd_exchange_strategy"]),
        (gk.openmm.enable_profiling, recipe["hremd_enable_profiling"]),
        (gk.relocation_mc.exchange_frequency, recipe["rmc_exchange_frequency"]),
        (gk.relocation_mc.num_candidate_sites, recipe["rmc_num_candidate_sites"]),
        (gk.relocation_mc.sphere_radius_offset_nm, recipe["rmc_sphere_radius_offset_nm"]),
        (gk.relocation_mc.sphere_radius_scale, recipe["rmc_sphere_radius_scale"]),
        (gk.relocation_mc.sphere_radius_nm, recipe["rmc_sphere_radius_nm"]),
        (gk.relocation_mc.temperature_K, recipe["rmc_temperature_K"]),
        (gk.relocation_mc.random_seed, recipe["rmc_random_seed"]),
        (gk.relocation_mc.orientations_enabled, recipe["rmc_orientations_enabled"]),
        (gk.relocation_mc.use_cavity_bias, recipe["rmc_use_cavity_bias"]),
        (gk.relocation_mc.exclude_alchemical_water, recipe["rmc_exclude_alchemical_water"]),
        (gk.relocation_mc.verbose_log, recipe["rmc_verbose_log"]),
    ]
    for gk_val, recipe_val in expected_pairs:
        assert gk_val == recipe_val
    # Low-level GlobalKeys keeps OpenMM-native + RMC-disabled safety defaults so
    # standalone vanilla MD / EM (FIRE2/heating) / CPU tests / Native CuPO stay valid;
    # ABFE Perturb stages explicitly forward CuPO + NVIDIA dynamics + shadow RMC from
    # ABFEInputConfig (matching recipes/default_abfe.yaml).
    assert gk.openmm.perturb_nonbonded_backend == "omm"
    assert gk.openmm.dynamics_backend == "openmm"
    assert gk.relocation_mc.enable is False
    assert gk.relocation_mc.use_omm_shadow_context is False
    assert recipe["perturb_nonbonded_backend"] == "cupo"
    assert recipe["dynamics_backend"] == "nvidia"
    assert recipe["rmc_enable"] is True
    assert recipe["rmc_use_omm_shadow_context"] is True


def test_openmm_native_recipe_yaml_exists_is_pure_ascii_and_valid(tmp_path):
    assert OPENMM_NATIVE_RECIPE_PATH.is_file(), f"Missing OpenMM-native recipe: {OPENMM_NATIVE_RECIPE_PATH}"
    raw_text = OPENMM_NATIVE_RECIPE_PATH.read_text(encoding="utf-8")
    non_ascii = [ch for ch in raw_text if ord(ch) > 127]
    assert not non_ascii, f"Found non-ASCII characters in {OPENMM_NATIVE_RECIPE_PATH}: {non_ascii[:10]}"

    with open(OPENMM_NATIVE_RECIPE_PATH) as fh:
        openmm_yaml = yaml.safe_load(fh)
    with open(DEFAULT_RECIPE_PATH) as fh:
        default_yaml = yaml.safe_load(fh)

    expected_fields = {f.name for f in fields(ABFEInputConfig) if f.name != "stage_overrides"}
    assert set(openmm_yaml.keys()) == expected_fields

    expected_overrides = {
        "perturb_nonbonded_backend": "omm",
        "dynamics_backend": "openmm",
        "rmc_use_omm_shadow_context": False,
    }
    for k, v in expected_overrides.items():
        assert openmm_yaml[k] == v
    for k in expected_fields - set(expected_overrides):
        assert openmm_yaml[k] == default_yaml[k], f"Unexpected drift in openmm_native_abfe.yaml field {k}"

    loaded = ABFEInputConfig.from_file(str(OPENMM_NATIVE_RECIPE_PATH))
    loaded.outdir = str(tmp_path / "openmm_out")
    loaded.check()
    assert loaded.perturb_nonbonded_backend == "omm"
    assert loaded.perturb_nonbonded_lrc is True
    assert loaded.dynamics_backend == "openmm"
    assert loaded.rmc_enable is True
    assert loaded.rmc_use_omm_shadow_context is False
    assert loaded.md_integrator_hmr == 3.0
    assert loaded.omm_platform == "CUDA"
    assert loaded.omm_precision == "mixed"


def test_default_and_openmm_native_recipes_route_backends_across_stages(tmp_path, monkeypatch):
    pytest.importorskip("rdkit.Chem")
    import felis.protocols.abfe_v2.stage_boresch as stage_boresch
    import felis.protocols.abfe_v2.stage_sysA as stage_sysA
    import felis.protocols.abfe_v2.stage_sysB as stage_sysB

    monkeypatch.chdir(tmp_path)
    job_context = JobContext("lig_recipe_routing")
    sdf = tmp_path / "lig.sdf"
    sdf.touch()
    itp = tmp_path / "lig.itp"
    itp.touch()
    (Path(job_context.prepare_dir) / "sysB.top").touch()

    class _Mol:
        pass

    monkeypatch.setattr("rdkit.Chem.SDMolSupplier", lambda *_a, **_kw: [_Mol()])
    monkeypatch.setattr("rdkit.Chem.GetFormalCharge", lambda _m: 0)
    for mod in (stage_boresch, stage_sysA, stage_sysB):
        monkeypatch.setattr(mod, "get_visible_cuda_devices", lambda: [0])
    monkeypatch.setattr(stage_boresch, "concatenate_trajectory_files", lambda *_a, **_kw: None)
    monkeypatch.setattr(stage_sysA, "_select_sysA_lambdas", lambda *_a, **_kw: [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    monkeypatch.setattr(stage_sysB, "_select_sysB_lambdas", lambda *_a, **_kw: [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]])
    monkeypatch.setattr(stage_sysA, "plot_lambda_schedule", lambda **_kw: None)
    monkeypatch.setattr(stage_sysB, "plot_lambda_schedule", lambda **_kw: None)

    recorded_cmds = []
    monkeypatch.setattr(job_context, "build_cuda_mps_command", lambda cmd, gpu_id=None: cmd)
    monkeypatch.setattr(job_context, "run_one_call", lambda cmd, **_kw: recorded_cmds.append(cmd) or 0)

    # 1. Default recipe (CuPO + NVIDIA dynamics + OMM-shadow RMC)
    acfg = ABFEInputConfig.from_file(str(DEFAULT_RECIPE_PATH))
    acfg.sdffile = str(sdf)
    acfg.itpfile = str(itp)
    acfg.outdir = str(tmp_path / "default_run")
    acfg.check()

    ABStageExecutionBase.create(
        ABStage.boresch_npt_v2, acfg=acfg, sdf_abs=str(sdf),
        planned_stages=[ABStage.boresch_npt_v2], job_context=job_context,
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysA_v2, acfg=acfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysA_v2], job_context=job_context,
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysB_v2, acfg=acfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysB_v2], job_context=job_context,
    ).exec()

    assert len(recorded_cmds) == 3
    boresch_cmd, sysA_cmd, sysB_cmd = recorded_cmds

    assert "s:openmm.perturb_nonbonded_backend:cupo" in boresch_cmd
    assert "b:openmm.perturb_nonbonded_lrc:true" in boresch_cmd
    assert "s:openmm.dynamics_backend:nvidia" in boresch_cmd
    assert not any("relocation_mc" in arg for arg in boresch_cmd)

    assert "s:openmm.perturb_nonbonded_backend:omm" in sysA_cmd
    assert "b:openmm.perturb_nonbonded_lrc:true" in sysA_cmd
    assert "s:openmm.dynamics_backend:nvidia" in sysA_cmd
    assert not any("relocation_mc" in arg for arg in sysA_cmd)

    assert "s:openmm.perturb_nonbonded_backend:cupo" in sysB_cmd
    assert "b:openmm.perturb_nonbonded_lrc:true" in sysB_cmd
    assert "s:openmm.dynamics_backend:nvidia" in sysB_cmd
    assert "i:relocation_mc.enable:1" in sysB_cmd
    assert "b:relocation_mc.use_omm_shadow_context:true" in sysB_cmd

    # 2. OpenMM-native compatible recipe (OMM + OpenMM dynamics + non-shadow RMC)
    recorded_cmds.clear()
    openmm_cfg = ABFEInputConfig.from_file(str(OPENMM_NATIVE_RECIPE_PATH))
    openmm_cfg.sdffile = str(sdf)
    openmm_cfg.itpfile = str(itp)
    openmm_cfg.outdir = str(tmp_path / "openmm_run")
    openmm_cfg.check()

    ABStageExecutionBase.create(
        ABStage.boresch_npt_v2, acfg=openmm_cfg, sdf_abs=str(sdf),
        planned_stages=[ABStage.boresch_npt_v2], job_context=job_context,
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysA_v2, acfg=openmm_cfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysA_v2], job_context=job_context,
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysB_v2, acfg=openmm_cfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysB_v2], job_context=job_context,
    ).exec()

    assert len(recorded_cmds) == 3
    boresch_omm, sysA_omm, sysB_omm = recorded_cmds
    for cmd in (boresch_omm, sysA_omm, sysB_omm):
        assert "s:openmm.perturb_nonbonded_backend:omm" in cmd
        assert "b:openmm.perturb_nonbonded_lrc:true" in cmd
        assert "s:openmm.dynamics_backend:openmm" in cmd
    assert "i:relocation_mc.enable:1" in sysB_omm
    assert "b:relocation_mc.use_omm_shadow_context:false" in sysB_omm


# ---------------------------------------------------------------------------
# 2. GlobalKeys and ABFEInputConfig validation, tkv, and CLI parsing
# ---------------------------------------------------------------------------


def test_global_keys_openmm_new_fields_and_bool_tkv_normalization():
    gk = GlobalKeys()
    assert gk.openmm.nonbonded_cutoff_nm == 1.0
    assert gk.openmm.ewald_error_tolerance == 0.0005
    assert gk.openmm.dispersion_correction is True
    assert gk.openmm.rigid_water is True
    assert gk.openmm.softcore_alpha == 1.0
    assert gk.openmm.exchange_strategy == "neighbor"
    assert gk.openmm.enable_profiling is False

    gk.update_by_tkv("f:openmm.nonbonded_cutoff_nm:1.2")
    gk.update_by_tkv("f:openmm.ewald_error_tolerance:0.0001")
    gk.update_by_tkv("i:openmm.dispersion_correction:0")
    gk.update_by_tkv("i:openmm.rigid_water:0")
    gk.update_by_tkv("f:openmm.softcore_alpha:0.5")
    gk.update_by_tkv("i:openmm.resume:0")
    gk.update_by_tkv("i:openmm.enable_profiling:1")
    gk.update_by_tkv("i:integrator.npt:1")
    gk.check()

    assert gk.openmm.nonbonded_cutoff_nm == 1.2
    assert gk.openmm.ewald_error_tolerance == 0.0001
    assert gk.openmm.dispersion_correction is False
    assert gk.openmm.rigid_water is False
    assert gk.openmm.softcore_alpha == 0.5
    assert gk.openmm.resume is False
    assert gk.openmm.enable_profiling is True
    assert gk.integrator.npt == 1


@pytest.mark.parametrize(
    ("tkv", "expected_error"),
    [
        ("f:openmm.nonbonded_cutoff_nm:0.0", AssertionError),
        ("f:openmm.ewald_error_tolerance:-1e-4", AssertionError),
        ("f:openmm.softcore_alpha:-0.1", AssertionError),
        ("s:openmm.exchange_strategy:all", AssertionError),
    ],
)
def test_global_keys_openmm_rejects_invalid_values(tkv, expected_error):
    gk = GlobalKeys()
    gk.update_by_tkv(tkv)
    with pytest.raises(expected_error):
        gk.check()


def test_global_keys_relocation_mc_bool_tkv_and_optional_fields():
    acfg = ABFEInputConfig(
        md_temperature_K=310.0,
        rmc_enable=True,
        rmc_temperature_K=310.0,
        rmc_verbose_log="/tmp/rmc_debug.log",
    )
    flags = acfg.relocation_mc_tkv()
    assert "f:relocation_mc.temperature_K:310.0" in flags
    assert "s:relocation_mc.verbose_log:/tmp/rmc_debug.log" in flags

    gk = GlobalKeys()
    for flag in flags:
        gk.update_by_tkv(flag)
    gk.check()

    assert gk.relocation_mc.enable is True
    assert gk.relocation_mc.temperature_K == 310.0
    assert gk.relocation_mc.verbose_log == "/tmp/rmc_debug.log"

    # Disabling RMC returns [] so non-RMC runs rely on GlobalKeys default (False).
    disabled_flags = ABFEInputConfig(rmc_enable=False, rmc_use_omm_shadow_context=False).relocation_mc_tkv()
    assert disabled_flags == []
    gk_disabled = GlobalKeys()
    gk_disabled.check()
    assert gk_disabled.relocation_mc.enable is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pro_ionic_strength": -0.1}, "pro_ionic_strength"),
        ({"sol_ionic_strength": -0.1}, "sol_ionic_strength"),
        ({"solvent_ions": []}, "solvent_ions"),
        ({"pro_box_padding_nm": 0.0}, "pro_box_padding_nm"),
        ({"sol_box_padding_nm": -0.5}, "sol_box_padding_nm"),
        ({"posres_k_kcal": -1.0}, "posres_k_kcal"),
        ({"posres_tol_angstrom": -0.1}, "posres_tol_angstrom"),
        ({"md_em_nsnapshots": 0}, "md_em_nsnapshots"),
        ({"md_em_nstep_per_snapshot": 0}, "md_em_nstep_per_snapshot"),
        ({"md_integrator_dt_ps": 0.0}, "md_integrator_dt_ps"),
        ({"md_integrator_hmr": 0.0}, "md_integrator_hmr"),
        ({"md_integrator_constraint_tol": 0.0}, "md_integrator_constraint_tol"),
        ({"md_integrator_friction_1_ps": -0.1}, "md_integrator_friction_1_ps"),
        ({"md_temperature_K": 0.0}, "md_temperature_K"),
        ({"md_pressure_bar": 0.0}, "md_pressure_bar"),
        ({"md_npt": 2}, "md_npt"),
        ({"md_npt_mc_freq": 0}, "md_npt_mc_freq"),
        ({"md_random_seed": -1}, "md_random_seed"),
        ({"omm_platform": "OpenCL"}, "omm_platform"),
        ({"omm_precision": "single"}, "omm_precision"),
        ({"omm_params_ecosystem": "amber"}, "omm_params_ecosystem"),
        ({"omm_nonbonded_cutoff_nm": 0.0}, "omm_nonbonded_cutoff_nm"),
        ({"omm_ewald_error_tolerance": 0.0}, "omm_ewald_error_tolerance"),
        ({"omm_softcore_alpha": -0.5}, "omm_softcore_alpha"),
        ({"boresch_n_states": 0}, "boresch_n_states"),
        ({"boresch_discard_frames": -1}, "boresch_discard_frames"),
        ({"k_r_a_dih": [2.0, 80.0]}, "k_r_a_dih"),
        ({"hremd_exchange_strategy": "all"}, "hremd_exchange_strategy"),
        ({"opt_lam_eta": 1.5}, "opt_lam_eta"),
        ({"opt_lam_charge_x0": 1.0}, "opt_lam_charge_x0"),
        ({"opt_lam_vdw_k": 0.0}, "opt_lam_vdw_k"),
        ({"rmc_temperature_K": 0.0}, "rmc_temperature_K"),
        ({"md_temperature_K": 310.0, "rmc_temperature_K": 305.0}, "rmc_temperature_K must match md_temperature_K"),
        ({"md_integrator_name": "BrownianIntegrator", "perturb_nonbonded_backend": "omm", "dynamics_backend": "openmm", "rmc_use_omm_shadow_context": False}, "LangevinMiddleIntegrator"),
        ({"md_integrator_name": "FIRE2", "perturb_nonbonded_backend": "omm", "dynamics_backend": "openmm", "rmc_use_omm_shadow_context": False}, "LangevinMiddleIntegrator"),
    ],
)
def test_abfe_input_config_rejects_invalid_values(tmp_path, kwargs, match):
    acfg = ABFEInputConfig(outdir=str(tmp_path), **kwargs)
    with pytest.raises(ValueError, match=match):
        acfg.check()


def test_abfe_cli_parser_parses_all_new_overrides():
    args = _build_parser().parse_args([
        "--sol_ionic_strength", "0.15",
        "--solvent_ions", "K", "CL",
        "--pro_box_padding_nm", "1.1",
        "--sol_box_padding_nm", "1.3",
        "--posres_k_kcal", "50.0",
        "--posres_tol_angstrom", "0.25",
        "--md_em_nsnapshots", "30",
        "--md_em_nstep_per_snapshot", "1000",
        "--md_integrator_name", "LangevinMiddleIntegrator",
        "--md_integrator_constraint_tol", "1e-7",
        "--md_integrator_friction_1_ps", "1.0",
        "--md_temperature_K", "310.0",
        "--md_pressure_bar", "1.0",
        "--md_npt", "0",
        "--md_npt_mc_freq", "50",
        "--md_random_seed", "42",
        "--omm_platform", "CPU",
        "--omm_precision", "double",
        "--omm_resume", "false",
        "--omm_nonbonded_cutoff_nm", "1.2",
        "--omm_ewald_error_tolerance", "0.0001",
        "--omm_dispersion_correction", "true",
        "--omm_rigid_water", "false",
        "--omm_softcore_alpha", "0.5",
        "--boresch_n_states", "6",
        "--boresch_discard_frames", "50",
        "--hremd_exchange_strategy", "neighbor",
        "--hremd_enable_profiling", "true",
        "--opt_lam_nsnapshots", "100",
        "--opt_lam_max_iter", "3",
        "--opt_lam_eta", "0.25",
        "--rmc_temperature_K", "305.0",
        "--rmc_verbose_log", "/tmp/rmc.log",
    ])

    assert args.sol_ionic_strength == 0.15
    assert args.solvent_ions == ["K", "CL"]
    assert args.pro_box_padding_nm == 1.1
    assert args.sol_box_padding_nm == 1.3
    assert args.posres_k_kcal == 50.0
    assert args.posres_tol_angstrom == 0.25
    assert args.md_em_nsnapshots == 30
    assert args.md_em_nstep_per_snapshot == 1000
    assert args.md_integrator_constraint_tol == 1e-7
    assert args.md_integrator_friction_1_ps == 1.0
    assert args.md_temperature_K == 310.0
    assert args.md_pressure_bar == 1.0
    assert args.md_npt == 0
    assert args.md_npt_mc_freq == 50
    assert args.md_random_seed == 42
    assert args.omm_platform == "CPU"
    assert args.omm_precision == "double"
    assert args.omm_resume is False
    assert args.omm_nonbonded_cutoff_nm == 1.2
    assert args.omm_ewald_error_tolerance == 0.0001
    assert args.omm_dispersion_correction is True
    assert args.omm_rigid_water is False
    assert args.omm_softcore_alpha == 0.5
    assert args.boresch_n_states == 6
    assert args.boresch_discard_frames == 50
    assert args.hremd_exchange_strategy == "neighbor"
    assert args.hremd_enable_profiling is True
    assert args.opt_lam_nsnapshots == 100
    assert args.opt_lam_max_iter == 3
    assert args.opt_lam_eta == 0.25
    assert args.rmc_temperature_K == 305.0
    assert args.rmc_verbose_log == "/tmp/rmc.log"


# ---------------------------------------------------------------------------
# 3. Stage forwarding: makebox, boresch, sysA, sysB, post_analysis
# ---------------------------------------------------------------------------


def test_makebox_forwards_all_system_prep_and_posres_settings(tmp_path, monkeypatch):
    captured_configs = []

    def _fake_prepare_system(config):
        captured_configs.append(config)
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "system.gro").touch()
        (output_dir / "system.top").touch()
        protein_heavy = {"PRO": [[3, 4]]} if config.protein_structure is not None else {}
        (output_dir / "atom_ids.json").write_text(json.dumps({
            "ligands": {"M00": [[0, 1, 2]]},
            "protein_heavy": protein_heavy,
        }))

    monkeypatch.setattr(stage_makebox, "prepare_system_bytemol", _fake_prepare_system)
    monkeypatch.setattr(stage_makebox, "check_water_model_compatibility", lambda *_a, **_kw: None)

    sdf = tmp_path / "lig.sdf"
    itp = tmp_path / "lig.itp"
    progro = tmp_path / "pro.gro"
    protop = tmp_path / "pro.top"
    for p in (sdf, itp, progro, protop):
        p.touch()

    out_root = tmp_path / "out"
    acfg = ABFEInputConfig(
        progro=str(progro),
        protop=str(protop),
        sdffile=str(sdf),
        itpfile=str(itp),
        outdir=str(out_root),
        water_model="opc3",
        pro_ionic_strength=0.15,
        sol_ionic_strength=0.10,
        solvent_ions=["K", "CL"],
        pro_box_padding_nm=1.1,
        sol_box_padding_nm=1.4,
        posres_k_kcal=50.0,
        posres_tol_angstrom=0.25,
    )
    acfg.check()
    job_context = JobContext(str(out_root / "lig"))
    stage = ABStageExecutionBase.create(
        ABStage.makebox,
        acfg,
        str(sdf),
        planned_stages=[ABStage.makebox],
        job_context=job_context,
    )
    stage.exec()

    assert len(captured_configs) == 2
    sysA_cfg = captured_configs[0]
    sysB_cfg = captured_configs[1]
    assert sysA_cfg.water_model == "opc3"
    assert sysA_cfg.solvent_concentration == 0.10
    assert sysA_cfg.solvent_ions == ["K", "CL"]
    assert sysA_cfg.box_padding == 1.4

    assert sysB_cfg.water_model == "opc3"
    assert sysB_cfg.solvent_concentration == 0.15
    assert sysB_cfg.solvent_ions == ["K", "CL"]
    assert sysB_cfg.box_padding == 1.1

    posres_a = json.loads((Path(job_context.prepare_dir) / "sysA_posres.json").read_text())
    posres_b = json.loads((Path(job_context.prepare_dir) / "sysB_posres.json").read_text())
    assert posres_a["posres"]["k_kcal"] == 50.0
    assert posres_a["posres"]["tol_angstrom"] == 0.25
    assert posres_b["posres"]["k_kcal"] == 50.0
    assert posres_b["posres"]["tol_angstrom"] == 0.25


def test_stage_boresch_forwards_em_npt_and_post_process_parameters(tmp_path, monkeypatch):
    import felis.protocols.abfe_v2.stage_boresch as stage_boresch
    import felis.protocols.boresch.main_boresch_restraints as main_boresch

    monkeypatch.chdir(tmp_path)
    calls = []

    monkeypatch.setattr(stage_boresch, "get_visible_cuda_devices", lambda: [0])
    monkeypatch.setattr(
        JobContext,
        "build_cuda_mps_command",
        lambda self, cmd, gpu_id=None: (calls.append(("mps", cmd, gpu_id)) or cmd),
    )

    def _fake_run(self, cmd, working_dir=None, extra_envs=None):
        calls.append(("run", cmd))
        em_pdb = Path(self.trj_dir) / "sysB_boresch_em.pdb"
        em_pdb.parent.mkdir(parents=True, exist_ok=True)
        em_pdb.touch()
        return 0

    monkeypatch.setattr(JobContext, "run_one_call", _fake_run)
    monkeypatch.setattr(
        stage_boresch,
        "concatenate_trajectory_files",
        lambda gk, trj_list, out_trj, discard=0: calls.append(("concat", len(trj_list), discard)),
    )
    monkeypatch.setattr(
        main_boresch,
        "generate_boresch_restraints",
        lambda **kwargs: calls.append(("gen_restraints", kwargs)),
    )

    sdf = tmp_path / "lig.sdf"
    sdf.touch()
    job_context = JobContext("lig")
    (Path(job_context.prepare_dir) / "sysB.top").touch()

    acfg = ABFEInputConfig(
        sdffile=str(sdf),
        outdir=str(tmp_path),
        md_em_nsnapshots=15,
        md_em_nstep_per_snapshot=250,
        md_temperature_K=310.0,
        md_pressure_bar=1.0,
        md_integrator_friction_1_ps=1.0,
        md_integrator_constraint_tol=1e-7,
        md_random_seed=77,
        omm_precision="double",
        perturb_nonbonded_backend="omm",
        dynamics_backend="openmm",
        rmc_use_omm_shadow_context=False,
        omm_nonbonded_cutoff_nm=1.2,
        omm_softcore_alpha=0.5,
        boresch_n_states=6,
        boresch_discard_frames=40,
        hremd_enable_profiling=True,
    )
    acfg.check()

    em_stage = ABStageExecutionBase.create(
        ABStage.boresch_em_v2, acfg, planned_stages=[ABStage.boresch_em_v2], job_context=job_context
    )
    em_stage.exec()

    em_cmd = calls[0][1]
    assert "i:integrator.nsnapshots:15" in em_cmd
    assert "i:integrator.nstep_per_snapshot:250" in em_cmd
    assert "f:integrator.targetT_K:310.0" in em_cmd
    assert "f:openmm.nonbonded_cutoff_nm:1.2" in em_cmd
    assert "i:integrator.randomseed:77" in em_cmd
    assert "f:integrator.dt_ps:0.002" in em_cmd
    assert "f:integrator.hmr:" in em_cmd
    assert "i:integrator.npt:0" in em_cmd

    npt_stage = ABStageExecutionBase.create(
        ABStage.boresch_npt_v2,
        acfg,
        sdf_abs=str(sdf),
        planned_stages=[ABStage.boresch_npt_v2],
        job_context=job_context,
    )
    npt_stage.exec()

    mps_call = next(c for c in calls if c[0] == "mps")
    npt_cmd = mps_call[1]
    assert "f:integrator.targetT_K:310.0" in npt_cmd
    assert "f:integrator.targetP_bar:1.0" in npt_cmd
    assert "f:integrator.friction_1_ps:1.0" in npt_cmd
    assert "f:integrator.constraint_tol:1e-07" in npt_cmd
    assert "i:integrator.randomseed:77" in npt_cmd
    assert "s:openmm.precision:double" in npt_cmd
    assert "f:openmm.nonbonded_cutoff_nm:1.2" in npt_cmd
    assert "f:openmm.softcore_alpha:0.5" in npt_cmd
    assert "i:openmm.enable_profiling:1" in npt_cmd
    assert not any("relocation_mc" in arg for arg in npt_cmd)
    rextkv = npt_cmd[npt_cmd.index("--rextkv") + 1:]
    assert rextkv == ["f:integrator.targetT_K:310.0"] * 6
    assert ("concat", 6, 40) in calls

    post_stage = ABStageExecutionBase.create(
        ABStage.boresch_post_process_v2,
        acfg,
        planned_stages=[ABStage.boresch_post_process_v2],
        job_context=job_context,
    )
    post_stage.exec()

    gen_call = next(c for c in calls if c[0] == "gen_restraints")
    assert gen_call[1]["temperature_K"] == 310.0


def test_stage_sysA_and_sysB_opt_lambdas_use_acfg_opt_parameters(tmp_path, monkeypatch):
    pytest.importorskip("rdkit.Chem")
    import felis.protocols.abfe_v2.stage_sysA as stage_sysA
    import felis.protocols.abfe_v2.stage_sysB as stage_sysB

    monkeypatch.chdir(tmp_path)
    job_context = JobContext("lig")
    sdf = tmp_path / "lig.sdf"
    sdf.touch()

    class _Mol:
        pass

    monkeypatch.setattr("rdkit.Chem.SDMolSupplier", lambda *_a, **_kw: [_Mol()])
    monkeypatch.setattr("rdkit.Chem.GetFormalCharge", lambda _m: 0)

    acfg = ABFEInputConfig(
        sdffile=str(sdf),
        outdir=str(tmp_path),
        opt_lam_nsnapshots=120,
        opt_lam_traj_interval=4000,
        opt_lam_exchange_interval=500,
        opt_lam_checkpoint_interval=16000,
        opt_lam_max_iter=3,
        opt_lam_eta=0.25,
        opt_lam_charge_k=6.0,
        opt_lam_charge_x0=0.4,
        opt_lam_vdw_k=9.0,
        opt_lam_vdw_x0=0.6,
    )
    acfg.check()

    for stage_enum, module in (
        (ABStage.sysA_opt_lambdas_v2, stage_sysA),
        (ABStage.sysB_opt_lambdas_v2, stage_sysB),
    ):
        del module
        stage = ABStageExecutionBase.create(
            stage_enum,
            acfg=acfg,
            sdf_abs=str(sdf),
            n_cuda_devices=1,
            planned_stages=[stage_enum],
            job_context=job_context,
        )
        assert stage._nsnapshots == 120
        assert stage._traj_interval == 4000
        assert stage._exchange_interval == 500
        assert stage._checkpoint_interval == 16000
        assert stage._max_iter == 3
        assert stage._eta == 0.25
        assert stage._charge_k == 6.0
        assert stage._charge_x0 == 0.4
        assert stage._vdw_k == 9.0
        assert stage._vdw_x0 == 0.6


def test_stage_post_analysis_and_calc_restraints_forward_temperature(tmp_path, monkeypatch):
    import felis.protocols.abfe_v2.stage_post_analysis as stage_post_analysis

    prepare_dir = tmp_path / "prepare"
    prepare_dir.mkdir()
    (prepare_dir / "sysB_lam.json").write_text(json.dumps({
        "ab": {"lam_list": [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]]}
    }))
    boresch_json = prepare_dir / "sys_boresch_cfg.json"
    boresch_json.write_text(json.dumps({
        "boresch": {
            "ligatoms": [0, 1, 2],
            "proatoms": [3, 4, 5],
            "r_theta_phi": [0.5, 90.0, 0.0],
            "alpha_beta_gamma": [90.0, 0.0, 0.0],
            "k_r_a_dih_kcal": [2.0, 80.0, 80.0],
        }
    }))

    # Verify calc_restraints directly respects custom temperature_K.
    out_298 = tmp_path / "out_298"
    out_310 = tmp_path / "out_310"
    out_298.mkdir()
    out_310.mkdir()
    main_fe_restraints.calc_restraints(str(boresch_json), str(out_298))
    main_fe_restraints.calc_restraints(str(boresch_json), str(out_310), temperature_K=310.0)
    dg_298 = float((out_298 / "boresch_restraints_correction.tsv").read_text().splitlines()[1].split("\t")[2])
    dg_310 = float((out_310 / "boresch_restraints_correction.tsv").read_text().splitlines()[1].split("\t")[2])
    assert not (out_298 / "R_fe_table.tsv").exists()
    assert dg_298 != dg_310

    # Verify stage_post_analysis passes acfg.md_temperature_K to calc_restraints.
    captured = {}
    monkeypatch.setattr(stage_post_analysis, "read_records", lambda *_a, **_kw: ([{}], {}))
    monkeypatch.setattr(stage_post_analysis, "generate_post_analysis_figures", lambda **_kw: None)
    monkeypatch.setattr(
        stage_post_analysis,
        "calc_restraints",
        lambda **kwargs: captured.update(kwargs),
    )

    job_context = types.SimpleNamespace(
        prepare_dir=str(prepare_dir),
        analysis_dir=str(tmp_path / "analysis"),
        trj_dir=str(tmp_path / "trj"),
        write_stage_done=lambda _stage: None,
    )
    acfg = ABFEInputConfig(outdir=str(tmp_path), md_temperature_K=310.0)
    stage = ABStageExecutionBase.create(
        ABStage.post_analysis_v2,
        acfg=acfg,
        planned_stages=[ABStage.post_analysis_v2],
        job_context=job_context,
    )
    stage.exec()
    assert captured["temperature_K"] == 310.0


# ---------------------------------------------------------------------------
# 4. omm_system, main_replica_exchange_v2, and hremd platform/nonbonded wiring
# ---------------------------------------------------------------------------


def test_omm_system_forwards_nonbonded_and_softcore_alpha(monkeypatch, tmp_path):
    pytest.importorskip("openmm")
    pytest.importorskip("ase")
    import felis.utils.omm.omm_system as omm_system

    calls = {}

    class FakePDB:
        def __init__(self):
            self.positions = []
            self.topology = self

        def getPeriodicBoxVectors(self):
            return [[], [], []]

    class FakeNonbonded:
        def __init__(self):
            self.dispersion_correction = None

        def setUseDispersionCorrection(self, flag):
            self.dispersion_correction = flag

    fake_nb = FakeNonbonded()

    class FakeTopFile:
        def __init__(self, filename, periodicBoxVectors=None):
            self.topology = object()

        def createSystem(self, **kwargs):
            calls["createSystem"] = kwargs
            return omm_system.System()

    monkeypatch.setattr(omm_system, "_get_pdb", lambda _p: FakePDB())
    monkeypatch.setattr(omm_system, "GromacsTopFile", FakeTopFile)
    monkeypatch.setattr(omm_system, "get_force_from_system_by_name", lambda _s, _n: fake_nb)

    top_path = tmp_path / "sys.top"
    crd_path = tmp_path / "sys.pdb"
    top_path.touch()
    crd_path.touch()

    gk = GlobalKeys()
    gk.filename.sys = str(top_path)
    gk.filename.crd = str(crd_path)
    gk.openmm.nonbonded_cutoff_nm = 1.2
    gk.openmm.ewald_error_tolerance = 0.0001
    gk.openmm.rigid_water = False
    gk.openmm.dispersion_correction = True

    omm_system._get_system_topology(gk)

    assert calls["createSystem"]["nonbondedCutoff"].value_in_unit(omm_system.unit.nanometer) == pytest.approx(1.2)
    assert calls["createSystem"]["ewaldErrorTolerance"] == pytest.approx(0.0001)
    assert calls["createSystem"]["rigidWater"] is False
    assert fake_nb.dispersion_correction is True

    # Also verify PerturbNonbondedForce receives softcore_alpha and ewaldErrorTolerance.
    captured_alphas = []
    captured_ewald_tols = []

    class FakePerturbNonbondedForce:
        PME = 1
        OMM = 0
        CuPO = 1

        def setBackend(self, _backend):
            pass

        def setUseDispersionCorrection(self, _enabled):
            pass

        def addParticle(self, *_args):
            pass

        def setSoftcoreAlpha(self, value):
            captured_alphas.append(value)

        def setNonbondedMethod(self, _method):
            pass

        def setCutoffDistance(self, _distance):
            pass

        def setEwaldErrorTolerance(self, tol):
            captured_ewald_tols.append(tol)

        def enableEnergyConstantCache(self, _enabled):
            pass

        def setLambdaSchedules(self, *_schedules):
            pass

        def addGlobalParameter(self, _name, _value):
            pass

        def addException(self, *_args):
            pass

    monkeypatch.setitem(
        sys.modules,
        "PerturbNonbondedPlugin",
        types.SimpleNamespace(PerturbNonbondedForce=FakePerturbNonbondedForce),
    )

    nbforce = omm_system.NonbondedForce()
    nbforce.addParticle(
        0.0 * omm_system.unit.elementary_charge,
        0.3 * omm_system.unit.nanometer,
        0.1 * omm_system.unit.kilojoule_per_mole,
    )
    schedules = {
        "lambdaA_charge": [1.0],
        "lambdaB_charge": [0.0],
        "lambdaC_charge": [0.0],
        "lambdaA_vdw": [1.0],
        "lambdaB_vdw": [0.0],
        "rest2_scale": [1.0],
    }

    nbforce.setEwaldErrorTolerance(0.0005)
    omm_system._make_perturb_nonbonded_force(
        nbforce=nbforce, natoms=1, alchem_atoms=[0], lambda_schedules=schedules, lambda_index=0
    )
    nbforce.setEwaldErrorTolerance(0.0001)
    omm_system._make_perturb_nonbonded_force(
        nbforce=nbforce,
        natoms=1,
        alchem_atoms=[0],
        lambda_schedules=schedules,
        lambda_index=0,
        softcore_alpha=0.5,
    )
    assert captured_alphas == [1.0, 0.5]
    assert captured_ewald_tols == [pytest.approx(0.0005), pytest.approx(0.0001)]

    # Verify OMM-only cu12 PerturbNonbondedPlugin (without setBackend/OMM/CuPO) works for OMM
    # and fails fast with a clear RuntimeError if CuPO is requested.
    class LegacyOmmOnlyPerturbForce:
        PME = 1

        def setUseDispersionCorrection(self, _enabled):
            pass

        def addParticle(self, *_args):
            pass

        def setSoftcoreAlpha(self, _value):
            pass

        def setNonbondedMethod(self, _method):
            pass

        def setCutoffDistance(self, _distance):
            pass

        def setEwaldErrorTolerance(self, _tol):
            pass

        def enableEnergyConstantCache(self, _enabled):
            pass

        def setLambdaSchedules(self, *_schedules):
            pass

        def addGlobalParameter(self, _name, _value):
            pass

        def addException(self, *_args):
            pass

    monkeypatch.setitem(
        sys.modules,
        "PerturbNonbondedPlugin",
        types.SimpleNamespace(PerturbNonbondedForce=LegacyOmmOnlyPerturbForce),
    )
    omm_system._make_perturb_nonbonded_force(
        nbforce=nbforce, natoms=1, alchem_atoms=[0], lambda_schedules=schedules, lambda_index=0, use_cupo=False
    )
    with pytest.raises(RuntimeError, match="does not support backend selection"):
        omm_system._make_perturb_nonbonded_force(
            nbforce=nbforce, natoms=1, alchem_atoms=[0], lambda_schedules=schedules, lambda_index=0, use_cupo=True
        )
    omm_system._validate_relocation_mc_force_backend(
        LegacyOmmOnlyPerturbForce(),
        types.SimpleNamespace(PerturbNonbondedForce=LegacyOmmOnlyPerturbForce),
        use_omm_shadow_context=False,
    )


def test_main_replica_exchange_v2_and_hremd_respect_platform_and_precision(monkeypatch, tmp_path):
    captured = {}
    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "test"
    gk.integrator.nsnapshots = 2
    gk.integrator.nstep_per_snapshot = 10
    gk.openmm.exchange_interval = 5
    gk.openmm.checkpoint_interval = 10
    gk.openmm.platform = "CPU"
    gk.openmm.precision = "double"
    gk.openmm.exchange_strategy = "neighbor"
    gk.openmm.enable_profiling = True
    gk.openmm.resume = False

    monkeypatch.setattr(main_replica_exchange_v2, "get_list_of_replicas", lambda _gks: [object()])
    monkeypatch.setattr(main_replica_exchange_v2, "run_hremd", lambda **kwargs: captured.update(kwargs))

    main_replica_exchange_v2.mainfunc([gk])

    assert captured["platform_name"] == "CPU"
    assert captured["precision"] == "double"
    assert captured["exchange_strategy"] == "neighbor"
    assert captured["enable_profiling"] is True
    assert captured["gpu_devices"] == []

    # Verify hremd.run_hremd handles non-CUDA platform without requiring GPUs or CUDA temp dirs.
    class _FakeIntegrator:
        def getStepSize(self):
            return 0.002

    class _FakeReplica:
        def __init__(self, replica_id):
            self.replica_id = replica_id
            self.topology = object()
            self.integrator = _FakeIntegrator()
            self.platform = None
            self.platform_properties = None

        def set_platform(self, platform, properties):
            self.platform = platform
            self.platform_properties = properties

    replicas = [_FakeReplica(0), _FakeReplica(1)]
    requested_platforms = []
    monkeypatch.setattr(
        hremd.mm.Platform,
        "getPlatformByName",
        lambda name: requested_platforms.append(name) or f"platform:{name}",
    )
    monkeypatch.setattr(hremd, "_start_and_wait_for_processes", lambda _p, _b: None)

    hremd.run_hremd(
        replicas=replicas,
        total_steps=2,
        exchange_interval=1,
        logger_record_interval=1,
        traj_record_interval=1,
        task_dir=str(tmp_path / "cpu_task"),
        temperature=298.15,
        gpu_devices=[],
        checkpoint_interval=1,
        resume=False,
        platform_name="CPU",
        precision="double",
    )

    assert requested_platforms == ["CPU"]
    assert all(r.platform == "platform:CPU" and r.platform_properties == {} for r in replicas)


def test_stage_sysA_and_sysB_forward_em_and_production_parameters(tmp_path, monkeypatch):
    pytest.importorskip("rdkit.Chem")
    import felis.protocols.abfe_v2.stage_sysA as stage_sysA
    import felis.protocols.abfe_v2.stage_sysB as stage_sysB

    monkeypatch.chdir(tmp_path)
    job_context = JobContext("lig")
    sdf = tmp_path / "lig.sdf"
    sdf.touch()
    itp = tmp_path / "lig.itp"
    itp.touch()

    class _Mol:
        pass

    monkeypatch.setattr("rdkit.Chem.SDMolSupplier", lambda *_a, **_kw: [_Mol()])
    monkeypatch.setattr("rdkit.Chem.GetFormalCharge", lambda _m: 0)
    monkeypatch.setattr(stage_sysA, "get_visible_cuda_devices", lambda: [0])
    monkeypatch.setattr(stage_sysB, "get_visible_cuda_devices", lambda: [0])
    monkeypatch.setattr(stage_sysA, "_select_sysA_lambdas", lambda *_a, **_kw: [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    monkeypatch.setattr(stage_sysB, "_select_sysB_lambdas", lambda *_a, **_kw: [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]])
    monkeypatch.setattr(stage_sysA, "plot_lambda_schedule", lambda **_kw: None)
    monkeypatch.setattr(stage_sysB, "plot_lambda_schedule", lambda **_kw: None)

    recorded_cmds = []

    def _fake_run(cmd, working_dir=None, extra_envs=None):
        recorded_cmds.append(cmd)
        for name in ("sysA_em.pdb", "sysB_boresch_filtered.pdb", "sysB_em.pdb"):
            (Path(job_context.trj_dir) / name).touch()
        return 0

    monkeypatch.setattr(job_context, "build_cuda_mps_command", lambda cmd, gpu_id=None: cmd)
    monkeypatch.setattr(job_context, "run_one_call", _fake_run)

    acfg = ABFEInputConfig(
        sdffile=str(sdf),
        itpfile=str(itp),
        outdir=str(tmp_path),
        md_em_nsnapshots=12,
        md_em_nstep_per_snapshot=200,
        md_temperature_K=305.0,
        md_pressure_bar=1.0,
        md_npt=0,
        md_npt_mc_freq=50,
        md_random_seed=99,
        omm_precision="double",
        perturb_nonbonded_backend="omm",
        dynamics_backend="openmm",
        rmc_use_omm_shadow_context=False,
        omm_resume=False,
        omm_nonbonded_cutoff_nm=1.1,
        omm_ewald_error_tolerance=0.0002,
        omm_dispersion_correction=True,
        omm_rigid_water=False,
        omm_softcore_alpha=0.5,
        hremd_enable_profiling=True,
        rmc_enable=True,
        rmc_temperature_K=305.0,
        rmc_verbose_log="/tmp/rmc_v.log",
    )
    acfg.check()

    ABStageExecutionBase.create(
        ABStage.sysA_em_v2, acfg=acfg, planned_stages=[ABStage.sysA_em_v2], job_context=job_context
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysA_v2, acfg=acfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysA_v2], job_context=job_context
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysB_em_v2, acfg=acfg, planned_stages=[ABStage.sysB_em_v2], job_context=job_context
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysB_v2, acfg=acfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysB_v2], job_context=job_context
    ).exec()

    assert len(recorded_cmds) == 5
    sysA_em_cmd = recorded_cmds[0]
    sysA_cmd = recorded_cmds[1]
    sysB_em1_cmd = recorded_cmds[2]
    sysB_em2_cmd = recorded_cmds[3]
    sysB_cmd = recorded_cmds[4]
    for em_cmd in (sysA_em_cmd, sysB_em1_cmd, sysB_em2_cmd):
        assert "i:integrator.nsnapshots:12" in em_cmd
        assert "i:integrator.nstep_per_snapshot:200" in em_cmd
        assert "f:integrator.targetT_K:305.0" in em_cmd
        assert "i:openmm.dispersion_correction:1" in em_cmd
        assert "i:openmm.rigid_water:0" in em_cmd

    for prod_cmd in (sysA_cmd, sysB_cmd):
        assert "i:integrator.npt:0" in prod_cmd
        assert "i:integrator.npt_mc_freq:50" in prod_cmd
        assert "i:integrator.randomseed:99" in prod_cmd
        assert "i:openmm.resume:0" in prod_cmd
        assert "f:openmm.nonbonded_cutoff_nm:1.1" in prod_cmd
        assert "f:openmm.ewald_error_tolerance:0.0002" in prod_cmd
        assert "f:openmm.softcore_alpha:0.5" in prod_cmd
        assert "i:openmm.enable_profiling:1" in prod_cmd

    assert not any("relocation_mc" in arg for arg in sysA_cmd)
    assert "f:relocation_mc.temperature_K:305.0" in sysB_cmd
    assert "s:relocation_mc.verbose_log:/tmp/rmc_v.log" in sysB_cmd


def test_generate_boresch_restraints_passes_custom_temperature(tmp_path, monkeypatch):
    import felis.protocols.boresch.main_boresch_restraints as main_boresch

    captured = {}
    monkeypatch.setattr(main_boresch, "find_boresch_anchors", lambda *_a, **_kw: ([1, 2, 3], [4, 5, 6]))
    monkeypatch.setattr(main_boresch, "process_trajectory_and_get_raw_counts", lambda *_a, **_kw: {})
    monkeypatch.setattr(main_boresch, "filter_and_mask_and_get_and_plot_histogram", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        main_boresch,
        "find_ideal_geometry",
        lambda _h: {"r0": 0.5, "theta0": 90.0, "phi0": 0.0, "alpha0": 90.0, "beta0": 0.0, "gamma0": 0.0},
    )
    monkeypatch.setattr(
        main_boresch,
        "calculate_and_write_dg_to_file",
        lambda outdir, T, ideal, kr, ka, kdih: captured.update({"T": T, "kr": kr}),
    )

    main_boresch.generate_boresch_restraints(
        kr=2.0,
        ka=80.0,
        kdih=80.0,
        lig_sdf="lig.sdf",
        sys_top="sysB.top",
        trj_dcd="trj.dcd",
        atom_ids_json="ids.json",
        outdir=str(tmp_path),
        temperature_K=310.0,
    )
    assert captured == {"T": 310.0, "kr": 2.0}


def test_replica_simulation_respects_rextkv_platform_and_precision(tmp_path, monkeypatch):
    import felis.app.dyn.replica_simulation as replica_sim

    captured = {}

    class FakeReplica:
        def __init__(self, **kwargs):
            captured["replica_init"] = kwargs
            self.context = types.SimpleNamespace(
                getState=lambda **_kw: types.SimpleNamespace(getPotentialEnergy=lambda: 0.0)
            )

        def set_integrator(self, itg):
            captured["integrator"] = itg

        def set_num_replicas(self, n):
            captured["num_replicas"] = n

        def set_platform(self, platform, props):
            captured["platform"] = platform
            captured["platform_properties"] = props

        def init_context(self):
            pass

        def open_trajectory(self, path, dt_ps):
            captured["traj"] = (path, dt_ps)

        def step(self, n):
            captured["step"] = n

        def write_trajectory(self):
            pass

        def close_trajectory(self):
            pass

    monkeypatch.setattr(replica_sim, "Replica", FakeReplica)
    monkeypatch.setattr(replica_sim, "get_system_topology", lambda gk, **_kw: (object(), object()))
    monkeypatch.setattr(replica_sim, "get_initial_pos_pbc", lambda _gk: (object(), object()))
    monkeypatch.setattr(replica_sim, "get_integrator", lambda gk: gk.integrator.targetT_K)
    monkeypatch.setattr(replica_sim.Platform, "getPlatformByName", lambda name: f"platform:{name}")

    replica_sim.mainfunc([
        "--tkv",
        f"s:dir.trj:{tmp_path}",
        "s:filename.stem:boresch_test",
        "s:openmm.platform:CPU",
        "s:openmm.precision:double",
        "i:integrator.nsnapshots:1",
        "i:integrator.nstep_per_snapshot:10",
        "--rextkv",
        "f:integrator.targetT_K:315.0",
    ])

    assert captured["replica_init"]["temperature"] == 315.0
    assert captured["integrator"] == 315.0
    assert captured["platform"] == "platform:CPU"
    assert captured["platform_properties"] == {}


def test_openmm_get_integrator_rejects_em_only_integrators_in_production():
    from openmm import BrownianIntegrator

    from felis.utils.omm.fire2_minimizer import FIRE2Integrator
    import felis.utils.omm.omm_system as omm_system

    for name in ("BrownianIntegrator", "FIRE2"):
        gk = GlobalKeys()
        gk.openmm.dynamics_backend = "openmm"
        gk.integrator.minimize = 0
        gk.integrator.name = name
        with pytest.raises(ValueError, match="Production MD requires LangevinMiddleIntegrator"):
            omm_system.get_integrator(gk)

    # EM stages (minimize=3 brownian / minimize=4 fire2) continue to work.
    gk_brownian = GlobalKeys()
    gk_brownian.openmm.dynamics_backend = "openmm"
    gk_brownian.integrator.minimize = 3
    gk_brownian.integrator.name = "BrownianIntegrator"
    assert isinstance(omm_system.get_integrator(gk_brownian), BrownianIntegrator)

    gk_fire2 = GlobalKeys()
    gk_fire2.openmm.dynamics_backend = "openmm"
    gk_fire2.integrator.minimize = 4
    gk_fire2.integrator.name = "FIRE2"
    assert isinstance(omm_system.get_integrator(gk_fire2), FIRE2Integrator)


def test_relocation_mc_rejects_mismatched_temperature_at_global_keys_layer():
    import felis.utils.omm.omm_system as omm_system

    gk = GlobalKeys()
    gk.openmm.perturb_nonbonded_backend = "omm"
    gk.integrator.targetT_K = 310.0
    gk.relocation_mc.enable = True
    gk.relocation_mc.temperature_K = 305.0
    with pytest.raises(ValueError, match="relocation_mc.temperature_K must match integrator.targetT_K"):
        omm_system.validate_relocation_mc_backend(gk, enable_perturb_nonbonded=True)

    gk.relocation_mc.temperature_K = 310.0
    omm_system.validate_relocation_mc_backend(gk, enable_perturb_nonbonded=True)
    gk.relocation_mc.temperature_K = None
    omm_system.validate_relocation_mc_backend(gk, enable_perturb_nonbonded=True)


def test_toml_recipes_exist_pure_ascii_and_match_explicit_stage_backends(tmp_path):
    for path in (
        DEFAULT_TOML_RECIPE_PATH,
        OPENMM_NATIVE_TOML_RECIPE_PATH,
        REPO_ROOT / "docs" / "abfe_toml_reference.md",
    ):
        assert path.is_file(), f"Missing file: {path}"
        raw_text = path.read_text(encoding="utf-8")
        non_ascii = [ch for ch in raw_text if ord(ch) > 127]
        assert not non_ascii, f"Non-ASCII in {path}: {non_ascii[:10]}"

    def_cfg = ABFEInputConfig.from_file(str(DEFAULT_TOML_RECIPE_PATH))
    assert def_cfg == ABFEInputConfig()
    def_cfg.outdir = str(tmp_path / "def_toml")
    def_cfg.check()

    # Verify explicit per-stage backends in recipes/default_abfe.toml (Scheme A).
    assert def_cfg.for_stage(ABStage.boresch_em_v2).dynamics_backend == "openmm"
    assert def_cfg.for_stage(ABStage.boresch_em_v2).omm_dispersion_correction is True
    assert def_cfg.for_stage(ABStage.boresch_npt_v2).perturb_nonbonded_backend == "cupo"
    assert def_cfg.for_stage(ABStage.boresch_npt_v2).dynamics_backend == "nvidia"
    assert def_cfg.for_stage(ABStage.sysA_em_v2).dynamics_backend == "nvidia"
    assert def_cfg.for_stage(ABStage.sysA_em_v2).omm_dispersion_correction is True
    assert def_cfg.for_stage(ABStage.sysA_opt_lambdas_v2).perturb_nonbonded_backend == "omm"
    assert def_cfg.for_stage(ABStage.sysA_opt_lambdas_v2).dynamics_backend == "nvidia"
    assert def_cfg.for_stage(ABStage.sysA_v2).perturb_nonbonded_backend == "omm"
    assert def_cfg.for_stage(ABStage.sysA_v2).dynamics_backend == "nvidia"
    assert def_cfg.for_stage(ABStage.sysB_em_v2).dynamics_backend == "openmm"
    assert def_cfg.for_stage(ABStage.sysB_em_v2).omm_dispersion_correction is True
    assert def_cfg.for_stage(ABStage.sysB_opt_lambdas_v2).perturb_nonbonded_backend == "cupo"
    assert def_cfg.for_stage(ABStage.sysB_opt_lambdas_v2).dynamics_backend == "nvidia"
    assert def_cfg.for_stage(ABStage.sysB_opt_lambdas_v2).rmc_enable is True
    assert def_cfg.for_stage(ABStage.sysB_opt_lambdas_v2).rmc_use_omm_shadow_context is True
    assert def_cfg.for_stage(ABStage.sysB_v2).perturb_nonbonded_backend == "cupo"
    assert def_cfg.for_stage(ABStage.sysB_v2).dynamics_backend == "nvidia"
    assert def_cfg.for_stage(ABStage.sysB_v2).rmc_enable is True
    assert def_cfg.for_stage(ABStage.sysB_v2).rmc_use_omm_shadow_context is True

    omm_cfg = ABFEInputConfig.from_file(str(OPENMM_NATIVE_TOML_RECIPE_PATH))
    omm_cfg.outdir = str(tmp_path / "omm_toml")
    omm_cfg.check()
    for st in (
        ABStage.boresch_npt_v2,
        ABStage.sysA_opt_lambdas_v2,
        ABStage.sysA_v2,
        ABStage.sysB_opt_lambdas_v2,
        ABStage.sysB_v2,
    ):
        assert omm_cfg.for_stage(st).perturb_nonbonded_backend == "omm"
        assert omm_cfg.for_stage(st).dynamics_backend == "openmm"
    assert omm_cfg.for_stage(ABStage.sysA_em_v2).dynamics_backend == "openmm"
    assert omm_cfg.for_stage(ABStage.sysB_v2).rmc_enable is True
    assert omm_cfg.for_stage(ABStage.sysB_v2).rmc_use_omm_shadow_context is False


def test_toml_stage_isolation_cli_override_and_relaxation_dynamics_forwarding(tmp_path, monkeypatch):
    pytest.importorskip("rdkit.Chem")
    import felis.protocols.abfe_v2.stage_boresch as stage_boresch
    import felis.protocols.abfe_v2.stage_sysA as stage_sysA
    import felis.protocols.abfe_v2.stage_sysB as stage_sysB

    custom_toml = tmp_path / "custom.toml"
    custom_toml.write_text(
        "\n".join([
            "[workflow]",
            "stages = ['build_box', 'water_relaxation', 'water_production', 'protein_relaxation', 'protein_production']",
            "",
            "[stages.water_relaxation]",
            "relaxation_method = 2",
            "dynamics_backend = 'nvidia'",
            "dispersion_correction = false",
            "snapshot_count = 15",
            "steps_per_snapshot = 400",
            "",
            "[stages.water_production]",
            "snapshot_count = 6",
            "steps_per_snapshot = 50000",
            "exchange_interval_steps = 250",
            "checkpoint_interval_steps = 100000",
            "perturb_backend = 'omm'",
            "dynamics_backend = 'nvidia'",
            "timestep_ps = 0.002",
            "hydrogen_mass_amu = 1.5",
            "",
            "[stages.protein_relaxation]",
            "relaxation_method = 4",
            "dynamics_backend = 'openmm'",
            "dispersion_correction = true",
            "snapshot_count = 25",
            "steps_per_snapshot = 600",
            "",
            "[stages.protein_production]",
            "snapshot_count = 12",
            "steps_per_snapshot = 125000",
            "exchange_interval_steps = 100",
            "checkpoint_interval_steps = 125000",
            "perturb_backend = 'cupo'",
            "dynamics_backend = 'nvidia'",
            "timestep_ps = 0.004",
            "hydrogen_mass_amu = 3.0",
            "relocation_enabled = true",
            "relocation_use_omm_shadow_context = true",
        ]),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    sdf = tmp_path / "lig.sdf"
    sdf.touch()
    itp = tmp_path / "lig.itp"
    itp.touch()

    acfg = ABFEInputConfig.from_file(str(custom_toml))
    acfg.update_by_dict({"sdffile": str(sdf), "itpfile": str(itp), "outdir": str(tmp_path)})
    acfg.check()

    # TOML stage names normalize to ABStage values.
    assert acfg.stages == ["makebox", "sysA_em_v2", "sysA_v2", "sysB_em_v2", "sysB_v2"]

    # Stage settings stay strictly isolated.
    sysA_cfg = acfg.for_stage(ABStage.sysA_v2)
    sysB_cfg = acfg.for_stage(ABStage.sysB_v2)
    assert sysA_cfg.md_sol_nsnapshots == 6
    assert sysA_cfg.md_traj_interval == 50000
    assert sysA_cfg.md_exchange_interval == 250
    assert sysA_cfg.md_integrator_dt_ps == 0.002
    assert sysA_cfg.md_integrator_hmr == 1.5
    assert sysB_cfg.md_pro_nsnapshots == 12
    assert sysB_cfg.md_traj_interval == 125000
    assert sysB_cfg.md_exchange_interval == 100
    assert sysB_cfg.md_integrator_dt_ps == 0.004
    assert sysB_cfg.md_integrator_hmr == 3.0

    # Verify relaxation stages forward dynamics_backend and stage-local dispersion_correction.
    job_context = JobContext("lig_toml")
    recorded_cmds = []

    def _fake_run(cmd, working_dir=None, extra_envs=None):
        recorded_cmds.append(cmd)
        for name in ("sysA_em.pdb", "sysB_boresch_filtered.pdb", "sysB_em.pdb"):
            (Path(job_context.trj_dir) / name).touch()
        return 0

    class _Mol:
        pass

    monkeypatch.setattr("rdkit.Chem.SDMolSupplier", lambda *_a, **_kw: [_Mol()])
    monkeypatch.setattr("rdkit.Chem.GetFormalCharge", lambda _m: 0)
    monkeypatch.setattr(stage_sysA, "get_visible_cuda_devices", lambda: [0])
    monkeypatch.setattr(stage_sysB, "get_visible_cuda_devices", lambda: [0])
    monkeypatch.setattr(stage_sysA, "_select_sysA_lambdas", lambda *_a, **_kw: [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    monkeypatch.setattr(stage_sysB, "_select_sysB_lambdas", lambda *_a, **_kw: [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]])
    monkeypatch.setattr(stage_sysA, "plot_lambda_schedule", lambda **_kw: None)
    monkeypatch.setattr(stage_sysB, "plot_lambda_schedule", lambda **_kw: None)
    monkeypatch.setattr(job_context, "build_cuda_mps_command", lambda cmd, gpu_id=None: cmd)
    monkeypatch.setattr(job_context, "run_one_call", _fake_run)

    ABStageExecutionBase.create(
        ABStage.sysA_em_v2, acfg=acfg, planned_stages=[ABStage.sysA_em_v2], job_context=job_context
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysB_em_v2, acfg=acfg, planned_stages=[ABStage.sysB_em_v2], job_context=job_context
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysA_v2, acfg=acfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysA_v2], job_context=job_context
    ).exec()
    ABStageExecutionBase.create(
        ABStage.sysB_v2, acfg=acfg, sdf_abs=str(sdf), n_cuda_devices=1,
        planned_stages=[ABStage.sysB_v2], job_context=job_context
    ).exec()

    sysA_em_cmd, sysB_em_cmd1, sysB_em_cmd2, sysA_prod_cmd, sysB_prod_cmd = recorded_cmds
    assert "s:openmm.dynamics_backend:nvidia" in sysA_em_cmd
    assert "i:openmm.dispersion_correction:0" in sysA_em_cmd
    assert "i:integrator.nsnapshots:15" in sysA_em_cmd
    assert "s:openmm.dynamics_backend:openmm" in sysB_em_cmd1
    assert "s:openmm.dynamics_backend:openmm" in sysB_em_cmd2
    assert "i:openmm.dispersion_correction:1" in sysB_em_cmd1
    assert "i:integrator.nsnapshots:25" in sysB_em_cmd1
    assert "f:integrator.dt_ps:0.002" in sysA_prod_cmd
    assert "f:integrator.hmr:1.5" in sysA_prod_cmd
    assert "i:openmm.exchange_interval:250" in sysA_prod_cmd
    assert "f:integrator.dt_ps:0.004" in sysB_prod_cmd
    assert "f:integrator.hmr:3.0" in sysB_prod_cmd
    assert "i:openmm.exchange_interval:100" in sysB_prod_cmd

    # CLI / update_by_dict override takes precedence over TOML per-stage value.
    acfg.update_by_dict({"md_pro_nsnapshots": 20})
    assert acfg.for_stage(ABStage.sysB_v2).md_pro_nsnapshots == 20
    # Unused import guard check: stage_boresch is also imported cleanly.
    assert stage_boresch is not None


def test_toml_validation_rejects_unknown_sections_keys_and_invalid_stage_backends(tmp_path):
    bad_section = tmp_path / "bad_section.toml"
    bad_section.write_text("[unknown]\nfoo = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level section"):
        ABFEInputConfig.from_file(str(bad_section))

    bad_stage = tmp_path / "bad_stage.toml"
    bad_stage.write_text("[stages.nonexistent]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown stage table"):
        ABFEInputConfig.from_file(str(bad_stage))

    bad_key = tmp_path / "bad_key.toml"
    bad_key.write_text("[stages.build_box]\ntypo = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key 'typo'"):
        ABFEInputConfig.from_file(str(bad_key))

    bad_water_cupo = tmp_path / "bad_water_cupo.toml"
    bad_water_cupo.write_text("[stages.water_production]\nperturb_backend = 'cupo'\n", encoding="utf-8")
    cfg = ABFEInputConfig.from_file(str(bad_water_cupo))
    cfg.outdir = str(tmp_path / "out1")
    with pytest.raises(ValueError, match="requires perturb_backend='omm'"):
        cfg.check()

    bad_fire2_nv = tmp_path / "bad_fire2_nv.toml"
    bad_fire2_nv.write_text(
        "[stages.protein_relaxation]\nrelaxation_method = 4\ndynamics_backend = 'nvidia'\n",
        encoding="utf-8",
    )
    cfg2 = ABFEInputConfig.from_file(str(bad_fire2_nv))
    cfg2.outdir = str(tmp_path / "out2")
    with pytest.raises(ValueError, match="requires dynamics_backend='openmm'"):
        cfg2.check()


def test_partial_toml_does_not_leak_shared_stage_keys_across_stages(tmp_path):
    partial_toml = tmp_path / "partial.toml"
    partial_toml.write_text(
        "\n".join([
            "[stages.water_production]",
            "snapshot_count = 6",
            "steps_per_snapshot = 50000",
            "exchange_interval_steps = 250",
            "checkpoint_interval_steps = 100000",
            "timestep_ps = 0.002",
            "hydrogen_mass_amu = 1.5",
            "dynamics_backend = 'openmm'",
        ]),
        encoding="utf-8",
    )
    cfg = ABFEInputConfig.from_file(str(partial_toml))
    cfg.outdir = str(tmp_path / "partial_out")
    cfg.check()

    sysA_cfg = cfg.for_stage(ABStage.sysA_v2)
    sysB_cfg = cfg.for_stage(ABStage.sysB_v2)
    boresch_cfg = cfg.for_stage(ABStage.boresch_npt_v2)

    # water_production gets its explicit overrides.
    assert sysA_cfg.md_sol_nsnapshots == 6
    assert sysA_cfg.md_traj_interval == 50000
    assert sysA_cfg.md_exchange_interval == 250
    assert sysA_cfg.md_checkpoint_interval == 100000
    assert sysA_cfg.md_integrator_dt_ps == 0.002
    assert sysA_cfg.md_integrator_hmr == 1.5
    assert sysA_cfg.dynamics_backend == "openmm"

    # Unmentioned protein_production and boresch_sampling retain clean defaults.
    assert sysB_cfg.md_pro_nsnapshots == 10
    assert sysB_cfg.md_traj_interval == 125000
    assert sysB_cfg.md_exchange_interval == 100
    assert sysB_cfg.md_checkpoint_interval == 125000
    assert sysB_cfg.md_integrator_dt_ps == 0.004
    assert sysB_cfg.md_integrator_hmr == 3.0
    assert sysB_cfg.dynamics_backend == "nvidia"
    assert sysB_cfg.perturb_nonbonded_backend == "cupo"
    assert boresch_cfg.md_exchange_interval == 100
    assert boresch_cfg.md_integrator_dt_ps == 0.004
    assert boresch_cfg.dynamics_backend == "nvidia"

    # OpenMM-native TOML also validates cleanly when switched to CPU platform.
    omm_cpu_toml = tmp_path / "openmm_cpu.toml"
    omm_cpu_toml.write_text(
        OPENMM_NATIVE_TOML_RECIPE_PATH.read_text(encoding="utf-8").replace(
            "platform = 'CUDA'", "platform = 'CPU'"
        ),
        encoding="utf-8",
    )
    cpu_cfg = ABFEInputConfig.from_file(str(omm_cpu_toml))
    cpu_cfg.outdir = str(tmp_path / "cpu_out")
    cpu_cfg.check()
    assert cpu_cfg.for_stage(ABStage.sysB_v2).omm_platform == "CPU"
    assert cpu_cfg.for_stage(ABStage.sysB_v2).perturb_nonbonded_backend == "omm"
    assert cpu_cfg.for_stage(ABStage.sysB_v2).dynamics_backend == "openmm"


def test_main_vanilla_heating_passes_kelvin_quantity_to_integrator_and_context(tmp_path, monkeypatch):
    import openmm.unit as unit
    import felis.protocols.dyn.main_vanilla as main_vanilla

    temp_calls = []
    vel_calls = []

    class _FakeIntegrator:
        def setTemperature(self, value):
            temp_calls.append(value)

    class _FakeState:
        def getPositions(self):
            return []

        def getPeriodicBoxVectors(self):
            return []

    class _FakeContext:
        def setVelocitiesToTemperature(self, value):
            vel_calls.append(value)

        def getState(self, **_kwargs):
            return _FakeState()

    class _FakeSim:
        topology = object()
        integrator = _FakeIntegrator()
        context = _FakeContext()

        def minimizeEnergy(self, tolerance=None, maxIterations=None):
            assert tolerance is not None
            assert maxIterations == 1000

        def step(self, _n):
            pass

    monkeypatch.setattr(main_vanilla, "get_simulation", lambda _gk: _FakeSim())
    monkeypatch.setattr(main_vanilla, "write_pdb", lambda *_args: None)

    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "heat_test"
    gk.integrator.minimize = 2
    gk.integrator.targetT_K = 25.0

    main_vanilla.mainfunc(gk)

    assert len(temp_calls) == 3
    assert all(unit.is_quantity(v) and v.unit == unit.kelvin for v in temp_calls)
    assert [v.value_in_unit(unit.kelvin) for v in temp_calls] == [10.0, 20.0, 30.0]
    assert len(vel_calls) == 3
    assert all(unit.is_quantity(v) and v.unit == unit.kelvin for v in vel_calls)


def test_toml_explicit_simulation_overrides_and_defaults(tmp_path):
    import tomllib

    # 1. Default recipes must not enable any *_override keys by default.
    for recipe_path in (DEFAULT_TOML_RECIPE_PATH, OPENMM_NATIVE_TOML_RECIPE_PATH):
        parsed = tomllib.loads(recipe_path.read_text(encoding="utf-8"))
        for st_name, st_table in parsed["stages"].items():
            enabled_overrides = [k for k in st_table if k.endswith("_override")]
            assert not enabled_overrides, f"{recipe_path.name} [stages.{st_name}] enables {enabled_overrides}"

    # 2. Valid *_override keys apply only to the target MD stage and emit correct tkv flags.
    override_toml = tmp_path / "override.toml"
    override_toml.write_text(
        "\n".join([
            "[simulation]",
            "platform = 'CUDA'",
            "precision = 'mixed'",
            "temperature_k = 298.15",
            "langevin_friction_per_ps = 0.5",
            "constraint_tolerance = 1.0e-6",
            "nonbonded_cutoff_nm = 1.0",
            "ewald_tolerance = 0.0005",
            "",
            "[stages.water_relaxation]",
            "relaxation_method = 2",
            "dynamics_backend = 'openmm'",
            "platform_override = 'CPU'",
            "precision_override = 'double'",
            "temperature_k_override = 310.0",
            "random_seed_override = 42",
            "",
            "[stages.water_production]",
            "perturb_backend = 'omm'",
            "dynamics_backend = 'openmm'",
            "integrator_override = 'LangevinMiddleIntegrator'",
            "langevin_friction_per_ps_override = 1.0",
            "constraint_tolerance_override = 1.0e-5",
            "nonbonded_cutoff_nm_override = 1.1",
            "ewald_tolerance_override = 0.0002",
            "rigid_water_override = true",
            "random_seed_override = 777",
        ]),
        encoding="utf-8",
    )
    cfg = ABFEInputConfig.from_file(str(override_toml))
    cfg.outdir = str(tmp_path / "override_out")
    cfg.check()

    em_cfg = cfg.for_stage(ABStage.sysA_em_v2)
    wat_cfg = cfg.for_stage(ABStage.sysA_v2)
    pro_cfg = cfg.for_stage(ABStage.sysB_v2)

    assert em_cfg.omm_platform == "CPU"
    assert em_cfg.omm_precision == "double"
    assert em_cfg.md_temperature_K == 310.0
    assert em_cfg.md_random_seed == 42

    assert wat_cfg.omm_platform == "CUDA"
    assert wat_cfg.md_temperature_K == 298.15
    assert wat_cfg.md_integrator_friction_1_ps == 1.0
    assert wat_cfg.md_integrator_constraint_tol == 1.0e-5
    assert wat_cfg.omm_nonbonded_cutoff_nm == 1.1
    assert wat_cfg.omm_ewald_error_tolerance == 0.0002
    assert wat_cfg.md_random_seed == 777
    wat_itg_tkv = wat_cfg.integrator_common_tkv()
    wat_omm_tkv = wat_cfg.openmm_common_tkv()
    assert "f:integrator.friction_1_ps:1.0" in wat_itg_tkv
    assert "f:integrator.constraint_tol:1e-05" in wat_itg_tkv
    assert "i:integrator.randomseed:777" in wat_itg_tkv
    assert "f:openmm.nonbonded_cutoff_nm:1.1" in wat_omm_tkv
    assert "f:openmm.ewald_error_tolerance:0.0002" in wat_omm_tkv

    # Unmentioned protein_production retains [simulation] defaults cleanly.
    assert pro_cfg.omm_platform == "CUDA"
    assert pro_cfg.omm_precision == "mixed"
    assert pro_cfg.md_temperature_K == 298.15
    assert pro_cfg.md_integrator_friction_1_ps == 0.5
    assert pro_cfg.md_integrator_constraint_tol == 1.0e-6
    assert pro_cfg.omm_nonbonded_cutoff_nm == 1.0
    assert pro_cfg.omm_ewald_error_tolerance == 0.0005
    assert pro_cfg.md_random_seed is None

    # 3. Bare [simulation] key inside an MD stage is rejected with a hint.
    bare_key = tmp_path / "bare_sim_key.toml"
    bare_key.write_text("[stages.water_production]\ntemperature_k = 310.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="use 'temperature_k_override'"):
        ABFEInputConfig.from_file(str(bare_key))

    # 4. *_override in a non-MD stage is rejected.
    non_md = tmp_path / "non_md_override.toml"
    non_md.write_text("[stages.post_analysis]\ntemperature_k_override = 310.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="only valid in MD stages"):
        ABFEInputConfig.from_file(str(non_md))

    # 5. Physics and backend invariants still apply to *_override values.
    bad_itg = tmp_path / "bad_itg_override.toml"
    bad_itg.write_text(
        "[stages.water_production]\ndynamics_backend = 'openmm'\nintegrator_override = 'BrownianIntegrator'\n",
        encoding="utf-8",
    )
    c_itg = ABFEInputConfig.from_file(str(bad_itg))
    c_itg.outdir = str(tmp_path / "bad_itg_out")
    with pytest.raises(ValueError, match="LangevinMiddleIntegrator"):
        c_itg.check()

    bad_cpu_cupo = tmp_path / "bad_cpu_cupo.toml"
    bad_cpu_cupo.write_text(
        "[stages.protein_production]\nplatform_override = 'CPU'\nperturb_backend = 'cupo'\n",
        encoding="utf-8",
    )
    c_cpu = ABFEInputConfig.from_file(str(bad_cpu_cupo))
    c_cpu.outdir = str(tmp_path / "bad_cpu_out")
    with pytest.raises(ValueError, match="CUDA platform with mixed precision"):
        c_cpu.check()

    bad_rmc_temp = tmp_path / "bad_rmc_temp.toml"
    bad_rmc_temp.write_text(
        "[stages.protein_production]\ntemperature_k_override = 310.0\nrelocation_temperature_k = 300.0\n",
        encoding="utf-8",
    )
    c_rmc = ABFEInputConfig.from_file(str(bad_rmc_temp))
    c_rmc.outdir = str(tmp_path / "bad_rmc_out")
    with pytest.raises(ValueError, match="rmc_temperature_K must match md_temperature_K"):
        c_rmc.check()

