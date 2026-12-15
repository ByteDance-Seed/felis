# ABFE v2 Stage-Grouped TOML Configuration Reference

FELIS supports both the **stage-grouped hierarchical TOML** configuration format
(`recipes/default_abfe.toml`, `recipes/openmm_native_abfe.toml`) and the legacy
flat YAML/JSON format (`recipes/default_abfe.yaml`, `examples/abfe/abfecfg.yaml`).

```bash
python3 -m felis.app.abfe --abfecfg recipes/default_abfe.toml \
    --progro input/protein.gro --protop input/protein.top \
    --sdffile input/ligand.sdf --itpfile input/ligand.itp \
    --outdir output_dir
```

CLI flags (`--<legacy_flat_key>`) continue to work with TOML configs and always
override values read from `--abfecfg`.

## Stage Name Mapping

`[workflow].stages` accepts `"all"`, any TOML stage name, or any legacy
`ABStage` name:

| TOML `[stages.<name>]` | Legacy `ABStage` | Default Backends (`default_abfe.toml`) |
|---|---|---|
| `build_box` | `makebox` | CPU (`bytemol SystemBuilder`) |
| `boresch_relaxation` | `boresch_em_v2` | `relaxation_method = 4` (FIRE2), `dynamics_backend = 'openmm'` |
| `boresch_sampling` | `boresch_npt_v2` | `perturb_backend = 'cupo'`, `dynamics_backend = 'nvidia'` |
| `boresch_restraints` | `boresch_post_process_v2` | CPU (ProLIF / histogram fit) |
| `water_relaxation` | `sysA_em_v2` | `relaxation_method = 2` (heating), `dynamics_backend = 'nvidia'` |
| `water_lambda_optimization` | `sysA_opt_lambdas_v2` | `perturb_backend = 'omm'` (small box), `dynamics_backend = 'nvidia'` |
| `water_production` | `sysA_v2` | `perturb_backend = 'omm'` (small box), `dynamics_backend = 'nvidia'` |
| `protein_relaxation` | `sysB_em_v2` | `relaxation_method = 4` (FIRE2), `dynamics_backend = 'openmm'` |
| `protein_lambda_optimization` | `sysB_opt_lambdas_v2` | `perturb_backend = 'cupo'`, `dynamics_backend = 'nvidia'`, `relocation_use_omm_shadow_context = true` |
| `protein_production` | `sysB_v2` | `perturb_backend = 'cupo'`, `dynamics_backend = 'nvidia'`, `relocation_use_omm_shadow_context = true` |
| `post_analysis` | `post_analysis_v2` | CPU (BAR / restraint correction) |

## Key Scoping Rules

- **`[runtime]`, `[input]`, `[output]`, `[workflow]`**: global run-level paths,
  environment variables (`environment` -> `env_list`), and stage list.
- **`[simulation]`**: global MD parameters shared across all MD stages
  (`platform`, `precision`, `topology_format`, `nonbonded_cutoff_nm`,
  `ewald_tolerance`, `rigid_water`, `integrator`, `constraint_tolerance`,
  `langevin_friction_per_ps`, `temperature_k`, `random_seed`).
- **`[stages.*]`**: stage-isolated parameters. Editing a key in one stage table
  (for example `snapshot_count`, `steps_per_snapshot`, `timestep_ps`,
  `hydrogen_mass_amu`, `dispersion_correction`, `alchemical_dispersion_correction`,
  `exchange_interval_steps`, `checkpoint_interval_steps`, `perturb_backend`,
  `dynamics_backend`, or `relocation_*`) applies **only** to that stage.
- **Explicit `*_override` keys in MD stages**: Any of the 8 MD stages
  (`*_relaxation`, `boresch_sampling`, `*_lambda_optimization`,
  `*_production`) may override any `[simulation]` shared default using the
  `<key>_override` suffix (`platform_override`, `precision_override`,
  `topology_format_override`, `nonbonded_cutoff_nm_override`,
  `ewald_tolerance_override`, `rigid_water_override`, `integrator_override`,
  `constraint_tolerance_override`, `langevin_friction_per_ps_override`,
  `temperature_k_override`, `random_seed_override`). No overrides are enabled
  by default. Bare `[simulation]` keys inside `[stages.*]` are rejected so
  overrides stay explicit, and all stage physics/backend validations still
  apply (e.g. production stages require `LangevinMiddleIntegrator`, and
  `platform_override='CPU'` cannot be paired with `perturb_backend='cupo'`).
  Non-MD stages (`build_box`, `boresch_restraints`, `post_analysis`) do not
  accept `*_override` keys.

## Global Section Key Mapping

| TOML Path | Legacy YAML / CLI Key |
|---|---|
| `runtime.environment` | `env_list` |
| `input.receptor_gro` | `progro` |
| `input.receptor_top` | `protop` |
| `input.cofactor_structures` | `cofsdfs` |
| `input.cofactor_topologies` | `cofitps` |
| `input.ligand_sdf` | `sdffile` |
| `input.ligand_itp` | `itpfile` |
| `output.results_dir` | `outdir` |
| `output.scratch_dir` | `tmpdir` |
| `workflow.stages` | `stages` |
| `simulation.platform` | `omm_platform` |
| `simulation.precision` | `omm_precision` |
| `simulation.topology_format` | `omm_params_ecosystem` |
| `simulation.nonbonded_cutoff_nm` | `omm_nonbonded_cutoff_nm` |
| `simulation.ewald_tolerance` | `omm_ewald_error_tolerance` |
| `simulation.rigid_water` | `omm_rigid_water` |
| `simulation.integrator` | `md_integrator_name` |
| `simulation.constraint_tolerance` | `md_integrator_constraint_tol` |
| `simulation.langevin_friction_per_ps` | `md_integrator_friction_1_ps` |
| `simulation.temperature_k` | `md_temperature_K` |
| `simulation.random_seed` | `md_random_seed` |

## Per-Stage Key Mapping

- **`[stages.build_box]`**: `water_model`, `protein_ionic_strength_mol_per_l`
  (`pro_ionic_strength`), `water_ionic_strength_mol_per_l`
  (`sol_ionic_strength`), `ion_residue_names` (`solvent_ions`),
  `protein_box_padding_nm` (`pro_box_padding_nm`), `water_box_padding_nm`
  (`sol_box_padding_nm`), `position_restraint_strength_kcal_per_mol_angstrom2`
  (`posres_k_kcal`), `position_restraint_radius_angstrom`
  (`posres_tol_angstrom`).
- **`[stages.*_relaxation]`**: `relaxation_method` (`md_sol_em_version` /
  `md_pro_em_version`), `dynamics_backend`, `dispersion_correction`
  (`omm_dispersion_correction`), `snapshot_count` (`md_em_nsnapshots`),
  `steps_per_snapshot` (`md_em_nstep_per_snapshot`).
- **`[stages.boresch_sampling]`**: `sampling_protocol`
  (`boresch_sampling_protocol`), `snapshot_count` (`md_boresch_nsnapshots`),
  `steps_per_snapshot` (`md_boresch_traj_interval`), `state_count`
  (`boresch_n_states`), `discard_frame_count` (`boresch_discard_frames`),
  plus common sampling keys.
- **`[stages.boresch_restraints]`**: `restraint_force_constants` (`k_r_a_dih`).
- **`[stages.*_lambda_optimization]`**: `lambda_schedule_json` (`wat_lam_json`
  / `pro_lam_json`), `snapshot_count` (`opt_lam_nsnapshots`),
  `steps_per_snapshot` (`opt_lam_traj_interval`), `exchange_interval_steps`
  (`opt_lam_exchange_interval`), `checkpoint_interval_steps`
  (`opt_lam_checkpoint_interval`), `max_iterations` (`opt_lam_max_iter`),
  `schedule_damping` (`opt_lam_eta`), `charge_sigmoid_steepness`
  (`opt_lam_charge_k`), `charge_sigmoid_midpoint` (`opt_lam_charge_x0`),
  `vdw_sigmoid_steepness` (`opt_lam_vdw_k`), `vdw_sigmoid_midpoint`
  (`opt_lam_vdw_x0`), plus common sampling keys (and `relocation_*` on protein).
- **`[stages.*_production]`**: `lambda_schedule_json` (`wat_lam_json` /
  `pro_lam_json`), `snapshot_count` (`md_sol_nsnapshots` / `md_pro_nsnapshots`),
  `steps_per_snapshot` (`md_traj_interval`), `exchange_interval_steps`
  (`md_exchange_interval`), `checkpoint_interval_steps`
  (`md_checkpoint_interval`), plus common sampling keys (and `relocation_*` on
  protein).
- **Common sampling keys**: `perturb_backend` (`perturb_nonbonded_backend`),
  `dynamics_backend`, `alchemical_dispersion_correction`
  (`perturb_nonbonded_lrc`), `softcore_alpha` (`omm_softcore_alpha`),
  `timestep_ps` (`md_integrator_dt_ps`), `hydrogen_mass_amu`
  (`md_integrator_hmr`), `ensemble` (`md_npt`), `pressure_bar`
  (`md_pressure_bar`), `barostat_interval_steps` (`md_npt_mc_freq`),
  `kernel_scratch_dir` (`omm_tmp_directory`), `resume_from_checkpoint`
  (`omm_resume`), `exchange_strategy` (`hremd_exchange_strategy`),
  `profiling_enabled` (`hremd_enable_profiling`).
- **Protein-leg RelocationMC keys**: `relocation_enabled` (`rmc_enable`),
  `relocation_use_omm_shadow_context` (`rmc_use_omm_shadow_context`),
  `relocation_interval_steps` (`rmc_exchange_frequency`),
  `relocation_candidate_site_count` (`rmc_num_candidate_sites`),
  `relocation_sphere_radius_offset_nm` (`rmc_sphere_radius_offset_nm`),
  `relocation_sphere_radius_scale` (`rmc_sphere_radius_scale`),
  `relocation_sphere_radius_nm` (`rmc_sphere_radius_nm`),
  `relocation_temperature_k` (`rmc_temperature_K`), `relocation_random_seed`
  (`rmc_random_seed`), `relocation_orientations_enabled`
  (`rmc_orientations_enabled`), `relocation_cavity_bias_enabled`
  (`rmc_use_cavity_bias`), `relocation_exclude_alchemical_water`
  (`rmc_exclude_alchemical_water`), `relocation_log_prefix` (`rmc_verbose_log`).
