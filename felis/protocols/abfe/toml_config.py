# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Hierarchical stage-grouped TOML loader and mapping helpers for ABFE v2."""

from pathlib import Path
import tomllib
from typing import Any


# Canonical mapping between human-readable TOML [stages.<name>] tables and
# ABStage enum values.
TOML_STAGE_TO_ABSTAGE: dict[str, str] = {
    "build_box": "makebox",
    "boresch_relaxation": "boresch_em_v2",
    "boresch_sampling": "boresch_npt_v2",
    "boresch_restraints": "boresch_post_process_v2",
    "water_relaxation": "sysA_em_v2",
    "water_lambda_optimization": "sysA_opt_lambdas_v2",
    "water_production": "sysA_v2",
    "protein_relaxation": "sysB_em_v2",
    "protein_lambda_optimization": "sysB_opt_lambdas_v2",
    "protein_production": "sysB_v2",
    "post_analysis": "post_analysis_v2",
}

ABSTAGE_TO_TOML_STAGE: dict[str, str] = {v: k for k, v in TOML_STAGE_TO_ABSTAGE.items()}

TOP_LEVEL_SECTIONS: frozenset[str] = frozenset({
    "runtime",
    "input",
    "output",
    "workflow",
    "simulation",
    "stages",
})

RUNTIME_KEY_MAP: dict[str, str] = {
    "environment": "env_list",
}

INPUT_KEY_MAP: dict[str, str] = {
    "receptor_gro": "progro",
    "receptor_top": "protop",
    "cofactor_structures": "cofsdfs",
    "cofactor_topologies": "cofitps",
    "ligand_sdf": "sdffile",
    "ligand_itp": "itpfile",
}

OUTPUT_KEY_MAP: dict[str, str] = {
    "results_dir": "outdir",
    "scratch_dir": "tmpdir",
}

WORKFLOW_KEY_MAP: dict[str, str] = {
    "stages": "stages",
}

SIMULATION_KEY_MAP: dict[str, str] = {
    "platform": "omm_platform",
    "precision": "omm_precision",
    "topology_format": "omm_params_ecosystem",
    "nonbonded_cutoff_nm": "omm_nonbonded_cutoff_nm",
    "ewald_tolerance": "omm_ewald_error_tolerance",
    "rigid_water": "omm_rigid_water",
    "integrator": "md_integrator_name",
    "constraint_tolerance": "md_integrator_constraint_tol",
    "langevin_friction_per_ps": "md_integrator_friction_1_ps",
    "temperature_k": "md_temperature_K",
    "random_seed": "md_random_seed",
}

# Explicit per-stage replacements for [simulation] shared defaults. The
# _override suffix distinguishes an intentional stage-level override from an
# ordinary stage setting; no overrides are enabled by default in the recipes.
SIMULATION_OVERRIDE_KEY_MAP: dict[str, str] = {
    f"{key}_override": field_name for key, field_name in SIMULATION_KEY_MAP.items()
}

MD_TOML_STAGES: frozenset[str] = frozenset({
    "boresch_relaxation",
    "boresch_sampling",
    "water_relaxation",
    "water_lambda_optimization",
    "water_production",
    "protein_relaxation",
    "protein_lambda_optimization",
    "protein_production",
})

_COMMON_SAMPLING_KEY_MAP: dict[str, str] = {
    "perturb_backend": "perturb_nonbonded_backend",
    "dynamics_backend": "dynamics_backend",
    "alchemical_dispersion_correction": "perturb_nonbonded_lrc",
    "softcore_alpha": "omm_softcore_alpha",
    "timestep_ps": "md_integrator_dt_ps",
    "hydrogen_mass_amu": "md_integrator_hmr",
    "ensemble": "md_npt",
    "pressure_bar": "md_pressure_bar",
    "barostat_interval_steps": "md_npt_mc_freq",
    "kernel_scratch_dir": "omm_tmp_directory",
    "resume_from_checkpoint": "omm_resume",
    "exchange_strategy": "hremd_exchange_strategy",
    "profiling_enabled": "hremd_enable_profiling",
}

_COMMON_OPT_KEY_MAP: dict[str, str] = {
    "snapshot_count": "opt_lam_nsnapshots",
    "steps_per_snapshot": "opt_lam_traj_interval",
    "exchange_interval_steps": "opt_lam_exchange_interval",
    "checkpoint_interval_steps": "opt_lam_checkpoint_interval",
    "max_iterations": "opt_lam_max_iter",
    "schedule_damping": "opt_lam_eta",
    "charge_sigmoid_steepness": "opt_lam_charge_k",
    "charge_sigmoid_midpoint": "opt_lam_charge_x0",
    "vdw_sigmoid_steepness": "opt_lam_vdw_k",
    "vdw_sigmoid_midpoint": "opt_lam_vdw_x0",
    **_COMMON_SAMPLING_KEY_MAP,
}

_COMMON_RELOCATION_KEY_MAP: dict[str, str] = {
    "relocation_enabled": "rmc_enable",
    "relocation_use_omm_shadow_context": "rmc_use_omm_shadow_context",
    "relocation_interval_steps": "rmc_exchange_frequency",
    "relocation_candidate_site_count": "rmc_num_candidate_sites",
    "relocation_sphere_radius_offset_nm": "rmc_sphere_radius_offset_nm",
    "relocation_sphere_radius_scale": "rmc_sphere_radius_scale",
    "relocation_sphere_radius_nm": "rmc_sphere_radius_nm",
    "relocation_temperature_k": "rmc_temperature_K",
    "relocation_random_seed": "rmc_random_seed",
    "relocation_orientations_enabled": "rmc_orientations_enabled",
    "relocation_cavity_bias_enabled": "rmc_use_cavity_bias",
    "relocation_exclude_alchemical_water": "rmc_exclude_alchemical_water",
    "relocation_log_prefix": "rmc_verbose_log",
}

STAGE_KEY_MAPS: dict[str, dict[str, str]] = {
    "build_box": {
        "water_model": "water_model",
        "protein_ionic_strength_mol_per_l": "pro_ionic_strength",
        "water_ionic_strength_mol_per_l": "sol_ionic_strength",
        "ion_residue_names": "solvent_ions",
        "protein_box_padding_nm": "pro_box_padding_nm",
        "water_box_padding_nm": "sol_box_padding_nm",
        "position_restraint_strength_kcal_per_mol_angstrom2": "posres_k_kcal",
        "position_restraint_radius_angstrom": "posres_tol_angstrom",
    },
    "boresch_relaxation": {
        "relaxation_method": "md_pro_em_version",
        "dynamics_backend": "dynamics_backend",
        "dispersion_correction": "omm_dispersion_correction",
        "snapshot_count": "md_em_nsnapshots",
        "steps_per_snapshot": "md_em_nstep_per_snapshot",
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "boresch_sampling": {
        "sampling_protocol": "boresch_sampling_protocol",
        "snapshot_count": "md_boresch_nsnapshots",
        "steps_per_snapshot": "md_boresch_traj_interval",
        "state_count": "boresch_n_states",
        "discard_frame_count": "boresch_discard_frames",
        "exchange_interval_steps": "md_exchange_interval",
        "checkpoint_interval_steps": "md_checkpoint_interval",
        **_COMMON_SAMPLING_KEY_MAP,
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "boresch_restraints": {
        "restraint_force_constants": "k_r_a_dih",
    },
    "water_relaxation": {
        "relaxation_method": "md_sol_em_version",
        "dynamics_backend": "dynamics_backend",
        "dispersion_correction": "omm_dispersion_correction",
        "snapshot_count": "md_em_nsnapshots",
        "steps_per_snapshot": "md_em_nstep_per_snapshot",
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "water_lambda_optimization": {
        "lambda_schedule_json": "wat_lam_json",
        **_COMMON_OPT_KEY_MAP,
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "water_production": {
        "lambda_schedule_json": "wat_lam_json",
        "snapshot_count": "md_sol_nsnapshots",
        "steps_per_snapshot": "md_traj_interval",
        "exchange_interval_steps": "md_exchange_interval",
        "checkpoint_interval_steps": "md_checkpoint_interval",
        **_COMMON_SAMPLING_KEY_MAP,
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "protein_relaxation": {
        "relaxation_method": "md_pro_em_version",
        "dynamics_backend": "dynamics_backend",
        "dispersion_correction": "omm_dispersion_correction",
        "snapshot_count": "md_em_nsnapshots",
        "steps_per_snapshot": "md_em_nstep_per_snapshot",
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "protein_lambda_optimization": {
        "lambda_schedule_json": "pro_lam_json",
        **_COMMON_OPT_KEY_MAP,
        **_COMMON_RELOCATION_KEY_MAP,
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "protein_production": {
        "lambda_schedule_json": "pro_lam_json",
        "snapshot_count": "md_pro_nsnapshots",
        "steps_per_snapshot": "md_traj_interval",
        "exchange_interval_steps": "md_exchange_interval",
        "checkpoint_interval_steps": "md_checkpoint_interval",
        **_COMMON_SAMPLING_KEY_MAP,
        **_COMMON_RELOCATION_KEY_MAP,
        **SIMULATION_OVERRIDE_KEY_MAP,
    },
    "post_analysis": {},
}

# Per-leg custom lambda schedules are shared between each leg's optimization
# and production stages (setting lambda_schedule_json in production skips
# lambda optimization, and vice versa).
_PAIRED_LEG_SHARED_FIELDS: frozenset[str] = frozenset({
    "wat_lam_json",
    "pro_lam_json",
})


def _compute_single_stage_flat_fields() -> frozenset[str]:
    counts: dict[str, int] = {}
    for key_map in STAGE_KEY_MAPS.values():
        for field_name in key_map.values():
            counts[field_name] = counts.get(field_name, 0) + 1
    return frozenset(
        field_name for field_name, count in counts.items() if count == 1
    ) | _PAIRED_LEG_SHARED_FIELDS


# Only single-stage-unique fields (plus paired per-leg lambda schedule paths)
# are mirrored onto flat ABFEInputConfig fields. Multi-stage shared keys stay
# strictly inside stage_overrides so partial TOML files never leak settings
# from one stage into another unmentioned stage.
_SINGLE_STAGE_FLAT_FIELDS: frozenset[str] = _compute_single_stage_flat_fields()

_PAIRED_LEG_PRECEDENCE: tuple[str, ...] = (
    "water_lambda_optimization",
    "water_production",
    "protein_lambda_optimization",
    "protein_production",
)


def normalize_stage_name(stage_name: str) -> str:
    """Normalize a TOML stage name or legacy ABStage name to ABStage.value."""
    if stage_name == "all":
        return "all"
    if stage_name in TOML_STAGE_TO_ABSTAGE:
        return TOML_STAGE_TO_ABSTAGE[stage_name]
    return stage_name


def _validate_table(
    table: Any,
    section_name: str,
    allowed_keys: dict[str, str],
    source: str,
) -> dict[str, Any]:
    if not isinstance(table, dict):
        raise ValueError(f"Section [{section_name}] in {source} must be a TOML table")
    mapped: dict[str, Any] = {}
    for key, value in table.items():
        if key not in allowed_keys:
            if section_name.startswith("stages."):
                stage_name = section_name.split(".", 1)[1]
                if key in SIMULATION_KEY_MAP and f"{key}_override" in allowed_keys:
                    raise ValueError(
                        f"Unknown key '{key}' in [{section_name}] of {source}; "
                        f"use '{key}_override' to override [simulation].{key}"
                    )
                if key in SIMULATION_OVERRIDE_KEY_MAP and stage_name not in MD_TOML_STAGES:
                    raise ValueError(
                        f"Unknown key '{key}' in [{section_name}] of {source} "
                        "([simulation] *_override keys are only valid in MD stages)"
                    )
            raise ValueError(f"Unknown key '{key}' in [{section_name}] of {source}")
        mapped[allowed_keys[key]] = value
    return mapped


def load_abfe_toml_file(path: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Parse a hierarchical ABFE TOML file into flat defaults and per-stage overrides."""
    path_str = str(path)
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    return parse_abfe_toml_dict(raw, source=path_str)


def parse_abfe_toml_dict(
    raw: dict[str, Any],
    source: str = "<toml>",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Validate and convert a parsed ABFE TOML mapping.

    Returns:
        A pair ``(flat_fields, stage_overrides)`` where ``flat_fields`` holds
        ``ABFEInputConfig`` constructor kwargs and ``stage_overrides`` maps
        each ``ABStage.value`` to the fields explicitly configured in its
        ``[stages.<name>]`` table.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"Top-level TOML document in {source} must be a table")

    for section in raw:
        if section not in TOP_LEVEL_SECTIONS:
            raise ValueError(f"Unknown top-level section [{section}] in {source}")

    flat_fields: dict[str, Any] = {}
    section_maps = (
        ("runtime", RUNTIME_KEY_MAP),
        ("input", INPUT_KEY_MAP),
        ("output", OUTPUT_KEY_MAP),
        ("workflow", WORKFLOW_KEY_MAP),
        ("simulation", SIMULATION_KEY_MAP),
    )
    for section_name, key_map in section_maps:
        if section_name in raw:
            flat_fields.update(_validate_table(raw[section_name], section_name, key_map, source))

    stage_overrides: dict[str, dict[str, Any]] = {}
    if "stages" in raw:
        stages_table = raw["stages"]
        if not isinstance(stages_table, dict):
            raise ValueError(f"Section [stages] in {source} must be a TOML table")
        for toml_stage_name, stage_cfg in stages_table.items():
            if toml_stage_name not in STAGE_KEY_MAPS:
                raise ValueError(f"Unknown stage table [stages.{toml_stage_name}] in {source}")
            mapped = _validate_table(
                stage_cfg,
                f"stages.{toml_stage_name}",
                STAGE_KEY_MAPS[toml_stage_name],
                source,
            )
            abstage_name = TOML_STAGE_TO_ABSTAGE[toml_stage_name]
            stage_overrides[abstage_name] = mapped

    # Mirror only single-stage-unique fields onto flat_fields so partial TOML
    # files never leak multi-stage settings (steps_per_snapshot, timestep_ps,
    # backends, etc.) across stages.
    for toml_stage_name, abstage_name in TOML_STAGE_TO_ABSTAGE.items():
        if abstage_name not in stage_overrides:
            continue
        for field_name, val in stage_overrides[abstage_name].items():
            if field_name in _SINGLE_STAGE_FLAT_FIELDS and field_name not in _PAIRED_LEG_SHARED_FIELDS:
                flat_fields[field_name] = val

    for toml_stage_name in _PAIRED_LEG_PRECEDENCE:
        abstage_name = TOML_STAGE_TO_ABSTAGE[toml_stage_name]
        if abstage_name not in stage_overrides:
            continue
        for field_name in _PAIRED_LEG_SHARED_FIELDS:
            if field_name in stage_overrides[abstage_name]:
                flat_fields[field_name] = stage_overrides[abstage_name][field_name]

    return flat_fields, stage_overrides
