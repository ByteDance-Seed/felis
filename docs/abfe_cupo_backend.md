# CuPO-Perturb in top-level ABFE v2 inputs

Top-level `felis.app.abfe --abfecfg` files are **not** GlobalKeys files. They
support both hierarchical stage-grouped TOML recipes (recommended:
`recipes/default_abfe.toml`, `recipes/openmm_native_abfe.toml`; see
`docs/abfe_toml_reference.md`) and legacy flat YAML recipes
(`recipes/default_abfe.yaml`, `recipes/openmm_native_abfe.yaml`). Backend
settings are forwarded before `--rextkv` to sysB production/lambda-optimization
HREMD commands and both Boresch NPT sampling modes. Solvent-leg (`sysA`)
production and lambda-optimization HREMD keep the `omm` Perturb backend (while
still honoring `perturb_nonbonded_lrc` and `dynamics_backend`), because small
~3 nm solvent boxes can violate CuPO's `>=3` cells/axis cell-list requirement at
startup or under NPT pressure fluctuations:

```yaml
perturb_nonbonded_backend: cupo
perturb_nonbonded_lrc: true
dynamics_backend: nvidia
rmc_enable: true
rmc_use_omm_shadow_context: true
```

Top-level ABFE v2 defaults (`ABFEInputConfig` and `recipes/default_abfe.toml`)
now use CuPO Perturb (`cupo`), LRC-on, NVIDIA dynamics (`nvidia`), and
RelocationMC with `rmc_use_omm_shadow_context: true`. For stock OpenMM /
CUDA 12 environments without CuPO or `nv_openmm_plugin`, use
`recipes/openmm_native_abfe.toml` (or set `perturb_nonbonded_backend: omm`,
`dynamics_backend: openmm`, `rmc_use_omm_shadow_context: false`). Low-level
`GlobalKeys` defaults remain `omm`, `openmm`, and `relocation_mc.enable=False`
so standalone vanilla MD and EM commands stay unaffected unless opted in.

Relaxation stages forward `dynamics_backend` as well: Langevin-based modes
(`none`, `l_bfgs`, `heating`, including `water_relaxation`) honor
`dynamics_backend`, whereas OpenMM-only minimizers (`brownian`, `fire2`,
including `boresch_relaxation` and `protein_relaxation`) always use
`dynamics_backend='openmm'`. Boresch NPT uses its existing Perturb
construction and receives the backend selection, but not RMC flags.

RMC remains **sysB-only**. If `rmc_enable: false`, set
`rmc_use_omm_shadow_context: false`; no RMC flags are added to sysA. CuPO+RMC without
explicit shadow opt-in fails before launching a subprocess. OMM-only acceptance
is an uncorrected mixed-Hamiltonian approximation, not a CuPO equilibrium guarantee.
Use a supporting Perturb/RMC plugin, matching OpenMM ABI and CuPO runtime.

`abfe_version` and `md_eq_nsnapshots` remain removed: migrated input files must
omit `abfe_version` and explicitly use
`md_boresch_nsnapshots` for Boresch sampling. Unknown keys still fail, rather than
being silently ignored.

The TKV parser now accepts `b:key:true/false` (also1/0) for strict boolean fields.
This avoids converting `perturb_nonbonded_lrc` or `use_omm_shadow_context` to
integers, which their existing validators intentionally reject. Old i/f/s TKV
behavior is unchanged.

Changing backend for an existing run is not a safe resume strategy: use a fresh
output directory. Ensure the installed FELIS package and native plugins match
these backend options before running.
