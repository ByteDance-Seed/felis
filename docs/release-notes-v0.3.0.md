# FELIS v0.3.0 — release-note draft

**Status:** Draft for the `v0.3.0` tag and release build. This document does not
mean the tag, release assets, or a package-index publication already exist.

FELIS v0.3.0 adds Times Square Sampling (TSS) as an optional ABFE production
sampler, improves restart reliability, and preserves compatibility with
historical free-energy analysis outputs. HREMD remains the default.

## Added in the final-release PR

- TSS production sampling for solvent (`sysA`) and complex (`sysB`) legs,
  including multiprocessing workers, per-window and global estimators,
  SQLite state/rung storage, NumPy replica checkpoints, and interrupt handling.
- `GKTss` configuration and ABFE options `tss_enable` (default `0`),
  `tss_sol_coord_invariant` (`0`), and `tss_pro_coord_invariant` (`1`).
  Built-in TSS window presets cover 24, 32, 80, and 96 lambda states.
- Direct simulation and analysis entry points:
  `python -m felis.app.dyn.tss` and `python -m felis.app.stats.tss`.
  TSS post-analysis produces the per-leg free-energy JSON files consumed by
  the existing `_abfe.tsv` aggregation workflow.
- A lightweight shared integrator factory for spawned workers, still exposed
  through the existing `felis.utils.omm.omm_system.get_integrator` entry point.
- Regression coverage for checkpoint cadence, interrupted runs, resume
  metadata, state persistence, stage dispatch, and analysis compatibility.
- Final package version `0.3.0` in Python metadata and release documentation.

## Fixes and compatibility

### Restart handling

HREMD now writes the actual manifest version into the SQLite version column.
Existing version-3 JSON manifests whose SQL version column was written as
`1` remain readable without rewriting the stored record. Interrupted-run
checks do not treat an uncommitted checkpoint as valid resume evidence.

TSS checkpoint metadata uses version **2**. `openmm.checkpoint_interval`
(and ABFE `md_checkpoint_interval`) is measured in **MD steps**, not updates.
It must be a positive multiple of the MD steps per update. For example,
125000 checkpoint steps / 2500 steps per update = 50 updates per checkpoint.
Version-1 TSS metadata and missing compatibility metadata are rejected;
do not edit metadata versions to bypass validation. With `resume: false`,
existing output is rejected, not deleted. HREMD and TSS checkpoints are not
interchangeable. Only load trusted TSS databases: saved estimator state
contains Python pickle objects.

### Restraint correction tables

New runs write `analysis/boresch_restraints_correction.tsv` instead of
`analysis/R_fe_table.tsv`. The summary reader accepts the old filename when
the new file is absent, so historical runs need no rename. If both exist,
the new file wins; an empty or corrupt new file does not silently fall back.
The `_abfe.tsv` columns, units, binding-energy sign, and uncertainty
aggregation are unchanged. Per-leg JSON energies are in kJ/mol; correction
tables and the combined summary are in kcal/mol.

## Also included since v0.2.0

These features were introduced in the v0.3.0 pre-release and are retained:

- Selectable OpenMM/CuPO PerturbNonbonded backends, optional NVIDIA dynamics,
  and a separate native CuPO backend for ordinary, non-alchemical MD.
- RelocationMC water sampling on the HREMD protein leg, including explicit
  OpenMM shadow-context mode for CuPO parents.
- OPC3 water-model support with topology compatibility checks.
- Independent alchemical 1-4 charge/LJ scaling and default torsion-lambda
  schedules with a `1/3` floor.
- Stage-grouped TOML configuration, explicit per-stage simulation overrides,
  and full YAML recipes for the default and OpenMM-native configurations.
- HREMD resume identity that distinguishes initialization seeds from restored
  checkpoint RNG state.

## Requirements and important limitations

| Component | Release requirement |
| --- | --- |
| Python | `>=3.11,<3.13` |
| OpenMM | `>=8.3` |
| CUDA Toolkit | `>=13.4` for the bundled native plugins |
| PerturbNonbondedPlugin | `0.2.0`, built with a matching CuPO runtime |
| RelocationMCPlugin | `0.2.0` when RMC is enabled; requires the matching Perturb plugin and CuPO runtime |
| NVIDIA dynamics | `nv_openmm_plugin` when `dynamics_backend: nvidia` |
| GROMACS | `>=2022.5` for system preparation |
| ProLIF | `2.0.3` with the bundled patch applied |

Both bundled native plugins strictly require CuPO and CUDA `>=13.4` to build
and load, **including when selecting the OMM backend at runtime**. Runtime
backend selection is not a way to remove those build dependencies.

- HREMD is still the default. TSS is opt-in and does not support RelocationMC;
  set both `rmc_enable: false` and `rmc_use_omm_shadow_context: false` for TSS.
- The default ABFE recipe uses CuPO/NVIDIA settings and enables RMC. Partial
  configurations disabling RMC or selecting OMM must also disable the shadow
  context. Review effective stage settings when migrating existing inputs.
- CuPO + RMC shadow mode uses OMM acceptance without an additional CuPO
  correction. It is an **uncorrected mixed-Hamiltonian approximation**, not
  a guarantee of CuPO-equilibrium-preserving Monte Carlo.
- Small solvent boxes can violate CuPO cell-list limits; the ABFE HREMD
  solvent leg stays on the OMM Perturb backend.
- Do not mix old LRC-off energy records/checkpoints with LRC-on runs or change
  Hamiltonian/backend settings silently when resuming.

See [installation instructions](../README.md#getting-started),
[TSS configuration](../examples/tss/README.md),
[TOML configuration](abfe_toml_reference.md), and
[backend caveats](cupo_perturb_hremd.md).

## Tag and build checklist for maintainers

1. Merge the reviewed release PR and select the approved commit for `v0.3.0`.
   Confirm package metadata, `felis.__version__`, and README all say `0.3.0`.
   Create the tag only after release approval; build from a clean checkout
   of that exact tag, not an unrelated working tree.
2. Build Python release artifacts in a Python 3.11 or 3.12 environment:

   ```bash
   python -m pip install build
   python -m build
   ```

   Expected names: `dist/felis-0.3.0.tar.gz` and
   `dist/felis-0.3.0-py3-none-any.whl`. Test the wheel in a fresh environment
   and verify the source archive's contents before uploading. The Python
   wheel is **not** a self-contained GPU runtime: OpenMM plugins, CuPO,
   NVIDIA dynamics, GROMACS, and patched ProLIF need separate installation.
3. Build and smoke-test the native plugins on a supported CUDA host using
   the README instructions, installing PerturbNonbondedPlugin before
   RelocationMCPlugin. If distributing native binaries, label their exact
   OpenMM, CUDA, Python, GPU-architecture, and CuPO compatibility separately.
   CuPO binaries are external; do not bundle them without distribution rights.
4. Generate SHA-256 checksums for the final artifacts, attach those artifacts
   and this finalized release note to the approved tag, and record the tested
   runtime versions. No package-index or GitHub Release publication is
   implied by the PR build check.

## Validation status of the release candidate

- Local unit suite: **930 passed, 5 skipped**, including patched ProLIF tests.
  One known macOS `/tmp` path-resolution test was excluded; optional installed
  native-plugin checks were skipped where the plugin was unavailable.
- Artifact-contract suite: **13 passed** (uses test doubles; not GPU validation).
- Statistics CLI regression coverage verifies current/legacy names,
  precedence, mixed runs, and failure on corrupt new tables.
- Built `felis-0.3.0-py3-none-any.whl` and verified version metadata consistency.
- Python compilation and whitespace checks passed.
- CUDA/GPU end-to-end execution and native plugin builds were **not** verified
  on the macOS validation host. The source distribution and clean-install
  release validation remain checklist items, not completed release claims.

## License

FELIS-owned code and RelocationMCPlugin use CC BY-NC 4.0;
PerturbNonbondedPlugin uses LGPL-3.0-or-later. Third-party and dataset licenses
remain as documented in [LICENSE](../LICENSE) and
[THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES).
