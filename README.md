<div align="center">
 👋 Hi, everyone! 
    <br>
    We are <b>ByteDance Seed team.</b>
</div>

<p align="center">
  You can get to know us better through the following channels👇
  <br>
  <a href="https://seed.bytedance.com/">
    <img src="https://img.shields.io/badge/Website-%231e37ff?style=for-the-badge&logo=bytedance&logoColor=white"></a>
  <a href="https://github.com/user-attachments/assets/5793e67c-79bb-4a59-811a-fcc7ed510bd4">
    <img src="https://img.shields.io/badge/WeChat-07C160?style=for-the-badge&logo=wechat&logoColor=white"></a>
 <a href="https://www.xiaohongshu.com/user/profile/668e7e15000000000303157d?xsec_token=ABl2-aqekpytY6A8TuxjrwnZskU-6BsMRE_ufQQaSAvjc%3D&xsec_source=pc_search">
    <img src="https://img.shields.io/badge/Xiaohongshu-%23FF2442?style=for-the-badge&logo=xiaohongshu&logoColor=white"></a>
  <a href="https://www.zhihu.com/org/dou-bao-da-mo-xing-tuan-dui/">
    <img src="https://img.shields.io/badge/zhihu-%230084FF?style=for-the-badge&logo=zhihu&logoColor=white"></a>
</p>

![seed logo](https://github.com/user-attachments/assets/c42e675e-497c-4508-8bb9-093ad4d1f216)


# Felis
<p align="center">
  <a href="https://arxiv.org/pdf/2603.22274">
    <img src="https://img.shields.io/badge/Felis-Arxiv-red"></a>
  <a href="https://creativecommons.org/licenses/by-nc/4.0/">
    <img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-blue"></a>
</p>

Felis (Free Energy of Ligand-protein InteractionS) is a source-available toolkit for automated and scalable protein-ligand absolute binding free energy (ABFE) calculations. It is designed for high-throughput structure-based drug discovery and supports a practical ABFE workflow without the scaffold constraints of RBFE methods.


## What's new in v0.3.0

- **Optional Times Square Sampling (TSS)** for both ABFE production legs,
  with multiprocessing workers, per-window/global free-energy estimators,
  SQLite state storage, replica checkpoints, and a standalone analysis CLI.
  HREMD remains the default (`tss_enable: 0`).
- **Safer restart handling:** TSS validates checkpoint compatibility and uses
  MD-step checkpoint intervals; HREMD records the actual manifest version in
  SQLite and preserves compatibility with existing version-3 JSON manifests
  whose SQL version field was previously written as `1`.
- **Compatible analysis outputs:** new runs write
  `analysis/boresch_restraints_correction.tsv`. The run-summary command still
  reads historical `R_fe_table.tsv` files when the new file is absent.
- **Final release metadata:** the Python package version is `0.3.0`. The
  previously introduced CuPO/OpenMM backend selection, NVIDIA dynamics,
  RelocationMC, OPC3 water support, and stage-grouped TOML recipes are retained.

See the [v0.3.0 release-note draft](docs/release-notes-v0.3.0.md) for the full
release scope, migration caveats, build checklist, and validation status.

## Getting started
### Prerequisites
* Python version >= 3.11, < 3.13
* CUDA Toolkit >= 13.4
* OpenMM >= 8.3
* CuPO runtime (required by both `PerturbNonbondedPlugin` and `RelocationMCPlugin`) and `nv_openmm_plugin` (required when `dynamics_backend: nvidia`)
* CMake, a C++ compiler, SWIG, NVIDIA `nvcc` (`>= 13.4`), and `pytest` (for running plugin/FELIS test suites)

### Release compatibility

| Component | Version |
| --- | --- |
| FELIS | 0.3.0 |
| PerturbNonbondedPlugin | 0.2.0 (CuPO required) |
| RelocationMCPlugin | 0.2.0 (CuPO required) |
| OpenMM | >= 8.3 |
| CUDA Toolkit | >= 13.4 |
| CuPO Runtime | Required by both plugins |

The native plugins use OpenMM CUDA implementation APIs and the CuPO runtime and
must be compiled against the installed OpenMM version, CUDA Toolkit `>= 13.4`,
and CuPO runtime.

### Dependencies

**OpenMM**

You can install OpenMM using `conda`:

```bash
conda install -c conda-forge "openmm>=8.3" "cuda-version=13.4"
```

**Custom OpenMM plugins**

Build the plugins from the repository root after activating the Python
environment that contains OpenMM, CUDA Toolkit `>= 13.4`, and the CuPO runtime.
`PerturbNonbondedPlugin` must be compiled and installed first:

```bash
./submodule/perturb-nonbonded-force/install.sh \
  --python "$(command -v python)" \
  --openmm-dir "$CONDA_PREFIX" \
  --cupo-runtime-dir "$CUPO_RUNTIME_DIR" \
  --prefix "$CONDA_PREFIX" \
  --build-dir "$PWD/build/perturb-nonbonded" \
  --cuda-tests on
```

The installer configures CMake, compiles the Reference and CUDA (OMM + CuPO)
kernels and Python wrapper, runs `ctest`, installs into the selected OpenMM
environment, and runs a Python loading test (including a CuPO CUDA smoke test).
Verify the installed module explicitly:

```bash
python -m PerturbNonbondedPlugin.testPluginInstallation
```

`RelocationMCPlugin` is required when `rmc_enable: true` (enabled by default in
ABFE v2 recipes). It strictly depends on the installed CuPO-enabled
`PerturbNonbondedPlugin` and CuPO runtime, so compile and install it second:

```bash
./submodule/openmm-relocationmc-plugin/install.sh \
  --python "$(command -v python)" \
  --openmm-dir "$CONDA_PREFIX" \
  --perturb-prefix "$CONDA_PREFIX" \
  --cupo-runtime-dir "$CUPO_RUNTIME_DIR" \
  --prefix "$CONDA_PREFIX" \
  --build-dir "$PWD/build/relocationmc" \
  --cuda-tests on
```

Verify the second plugin:

```bash
python -m RelocationMCPlugin.testPluginInstallation
```

Both builds strictly require CUDA Toolkit `>= 13.4` and the CuPO runtime and
write native libraries into `$CONDA_PREFIX/lib/plugins`. Their installers fail
early if `nvcc` (`>= 13.4`), OpenMMCUDA, the CuPO runtime, or the required
CuPO-enabled PerturbNonbonded headers and libraries are unavailable. In a
driverless build image, replace `--cuda-tests on` with `--cuda-tests auto`; CUDA
and CuPO compilation remain mandatory. Run either installer with `--help` for
all build and installation options.

For optional backend configuration (CuPO Perturb HREMD, native CuPO vanilla MD,
NVIDIA dynamics, and RelocationMC OMM shadow mode), see the guides under
[`docs/`](docs/):
- [ABFE v2 TOML configuration reference](docs/abfe_toml_reference.md) (see also `recipes/default_abfe.toml` and `recipes/openmm_native_abfe.toml`)
- [ABFE CuPO backend options](docs/abfe_cupo_backend.md)
- [CuPO PerturbNonbonded HREMD](docs/cupo_perturb_hremd.md)
- [Native CuPO vanilla MD](docs/cupo_native_vanilla.md)
- [RelocationMC backends and OMM shadow mode](docs/relocation_mc_backends.md)

**Gromacs**

You can easily install Gromacs using the `apt` package manager on Debian/Ubuntu-based systems:

```bash
sudo apt update
sudo apt install gromacs
```

Once the installation is complete, verify that your Gromacs version is `2022.5` or higher:

```bash
gmx --version
```

**ProLIF**

FELIS requires a patched ProLIF 2.0.3 installation. ProLIF is intentionally not
installed as a Python package dependency, so install it from source before
installing FELIS:

```bash
git clone https://github.com/chemosim-lab/ProLIF.git
cd ProLIF
git checkout v2.0.3
git apply ../submodule/prolif.patch
pip install .
cd ..
```

### Installation

After installing the dependencies and required native plugin, install FELIS:

```bash
pip install .
```

## Quick Start Example

We provide an example ABFE calculation in the `examples/abfe/` directory. This example requires **8 GPUs** to run.

```bash
cd examples/abfe/
bash run.sh
```

The script prepares input files from `pl_bfe_dataset` and runs the full ABFE workflow.
The example configuration uses the default CuPO + NVIDIA dynamics backend and
enables RelocationMC by default (`rmc_enable: true`), which applies only to the
protein/sysB leg and requires `RelocationMCPlugin` and `nv_openmm_plugin` to be
installed (set `rmc_enable: false` and `rmc_use_omm_shadow_context: false` to
run without RelocationMC). To run against the stock OpenMM reference
Hamiltonian instead of CuPO/NVIDIA dynamics, use
`recipes/openmm_native_abfe.toml` (or set `perturb_nonbonded_backend: omm`,
`dynamics_backend: openmm`, `rmc_use_omm_shadow_context: false`).

### TSS checkpoint and resume settings

Set `tss_enable: 1` to use TSS for the ABFE production legs; keep
`rmc_enable: false` and `rmc_use_omm_shadow_context: false` because TSS with
RelocationMC is not supported.
`md_checkpoint_interval` remains a number of **MD steps**, just as for HREMD.
TSS validates that it is a positive multiple of `md_traj_interval` and derives
the update cadence internally. For example, `125000` checkpoint steps and
`2500` steps per update mean a checkpoint every `50` updates. Do not put `50`
in the checkpoint setting. The configured DCD interval uses the same MD-step
units.

For direct TSS runs, use `openmm.checkpoint_interval` and `openmm.resume` in
the simulation config. With `resume: false`, existing database, replica
checkpoint or trajectory output for the selected directory/stem causes an
error; TSS does not delete it or resume it silently. Checkpoint compatibility
metadata now uses version 2; legacy version-1 records are rejected rather
than reinterpreted with the new interval units.

The ABFE TSS window presets support 24, 32, 80, and 96 lambda states.
`tss_sol_coord_invariant` defaults to `0` and `tss_pro_coord_invariant` to `1`.
For an existing YAML ABFE input, a 5 ns-per-replica production example is:

```yaml
tss_enable: 1
rmc_enable: false
rmc_use_omm_shadow_context: false
md_integrator_dt_ps: 0.004
md_traj_interval: 2500
md_checkpoint_interval: 125000
md_sol_nsnapshots: 500
md_pro_nsnapshots: 500
```

This is an overlay, not a complete input: retain the required receptor,
ligand, topology, and other simulation settings. It runs 500 updates of
2500 MD steps at 0.004 ps per step, with checkpoints every 50 updates.

See [the TSS configuration example](examples/tss/README.md) for equivalent
`--cfg` and `--tkv` settings, resume behavior and legacy-checkpoint handling.

### Analysis output compatibility

Both production samplers feed the existing ABFE run-summary workflow:

```bash
python -m felis.app.stats.dg_group_one_run --dir output_dir
```

This writes `output_dir/_abfe.tsv`. The per-leg
`analysis/sysA_free_energy.json` and `analysis/sysB_free_energy.json` contain
`Delta_f` and `dDelta_f` in kJ/mol; the Boresch correction table is in kcal/mol.
The combined summary retains its existing kcal/mol units and sign convention.

The correction writer now uses `boresch_restraints_correction.tsv`. The
summary reader accepts the legacy `R_fe_table.tsv` **only if the new file is
absent**; when both exist, the new file takes precedence. An empty or corrupt
new table is not silently replaced by the legacy table. Existing results do
not need to be renamed. This filename compatibility does not imply that
HREMD and TSS checkpoints are interchangeable.

## License
- FELIS-owned code and documentation are licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/), except where a file or directory states otherwise.
- `submodule/openmm-relocationmc-plugin/` is licensed under [CC BY-NC 4.0](submodule/openmm-relocationmc-plugin/LICENSE).
- `submodule/perturb-nonbonded-force/` is licensed under the [GNU Lesser General Public License v3.0 or later](submodule/perturb-nonbonded-force/LICENSE). Portions adapted from OpenMM 8.5.0 `NonbondedForce` retain their embedded MIT or LGPL notices.
- `pl_bfe_dataset/` and its subdirectories retain their own license files. In particular, the dataset root is CC BY 4.0, while some included collections use Apache-2.0 or MIT terms.
- Third-party portions retain the copyright and license notices included in their source files and in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## Citation
If you find Felis useful for your research and applications, feel free to give us a star ⭐ or cite us using:

```bibtex
@misc{liu2026developmentlargescalebenchmarksproteinligand,
      title={Development and large-scale benchmarks of a protein-ligand absolute binding free energy toolkit}, 
      author={Yu Liu and Ailun Wang and Yu Xia and Zhi Wang and Wen Yan},
      year={2026},
      eprint={2603.22274},
      archivePrefix={arXiv},
      primaryClass={physics.comp-ph},
      url={https://arxiv.org/abs/2603.22274}, 
}
```

## About [ByteDance Seed Team](https://seed.bytedance.com/)

Founded in 2023, ByteDance Seed Team is dedicated to crafting the industry's most advanced AI foundation models. The team aspires to become a world-class research team and make significant contributions to the advancement of science and society.

<!-- 注释：About ByteDance Seed Team可直接复制使用 -->
