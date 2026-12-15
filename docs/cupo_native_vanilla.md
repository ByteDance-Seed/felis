# Native CuPO in vanilla MD

This documents **native NV CuPO NonbondedForce**,
not the CuPO backend of PerturbNonbondedForce. The integration targets the tested
`nv_openmm_plugin` 0.3.5 API, CUDA mixed precision and ordinary periodic GROMACS
systems. It uses Standard pair interactions (ordinary LJ plus Prolate
 electrostatics), not an alchemical Custom expression.

## Configuration

```yaml
filename:
  stem: md
  sys: /absolute/path/system.top
  crd: /absolute/path/equilibrated.pdb  # .gro is also supported

dir:
  trj: /absolute/path/new-native-md-output

openmm:
  platform: CUDA
  precision: mixed
  nonbonded_backend: cupo_native
  native_cupo_lrc: true
  dynamics_backend: nvidia            # or openmm

integrator:
  name: LangevinMiddleIntegrator
  dt_ps: 0.002
  npt: 1                             # 0 = NVT
  npt_mc_freq: 25
  targetT_K: 298.15
  targetP_bar: 1.01325
  randomseed: 2468
  nstep_per_snapshot: 500
  nsnapshots: 20

ab:
  ligatoms: null
  lam_list: null

relocation_mc:
  enable: false
```

```bash
CUDA_VISIBLE_DEVICES=0 python -m felis.app.dyn.vanilla --cfg native-md.yaml
```

Install a matching OpenMM / CUDA runtime and `nv_openmm_plugin` in this Python
environment first. A Perturb wheel is **not** a substitute for the native plugin.
Missing or incompatible native libraries raise an error: no silent stock fallback.
Default `nonbonded_backend: openmm` does not import the optional native plugin.

## Independent selections

| Setting | Scope |
|---|---|
| `nonbonded_backend: openmm` (default) | Existing ordinary OpenMM/non-Perturb path |
| `nonbonded_backend: cupo_native` | Native nonbonded force, vanilla MD only |
| `perturb_nonbonded_backend: omm/cupo` | Alchemical Perturb path |
| `dynamics_backend: openmm/nvidia` | Select integrator and NPT barostat independently |

Do not set `perturb_nonbonded_backend: cupo` together with `cupo_native`. Leave
its default `omm` value; no Perturb force is created in native vanilla MD.
With NVIDIA dynamics, the existing NV LangevinMiddle integrator and optional NV
barostat are used; NV handles COM removal, without adding a duplicate remover.
With OpenMM dynamics, stock integration/barostat/COM behavior is retained.
No promise is made that all restraint/force combinations support whole-step graphs.
The integration does not change global CuPO graph/convolution environment flags.

## Hamiltonian and invariants

- Conversion occurs after the GROMACS System and force groups are prepared,
  before Context creation. Exactly one ordinary NonbondedForce is replaced.
- Copies particles, physical exceptions, their periodic flag, and supported native
  parameter definitions via the native converting constructor. Masses, constraints,
  bonded/restraint forces, timestep, cutoff and constraint tolerance are not changed.
- PME source electrostatics become native **Prolate**. Numerical results need not
  be bitwise equal to stock PME. The source tolerance/pinned-mesh limitations of
  the native constructor are not silently relaxed.
- **Native LJ LRC defaults ON** through `native_cupo_lrc: true`, deliberately
  independent of Felis's historical ordinary GROMACS force setting (OFF).
  `perturb_nonbonded_lrc` does not control this force. Explicit false logs a warning.
  There is no extra CustomVolumeForce and no double counting.
- For a matched stock comparison, explicitly enable the stock source's LRC too.
  Prior tail-OFF benchmarks/trajectories are not reclassified as this Hamiltonian.
- Only PME source conversion is integrated here. Nonperiodic methods, LJPME and
  reciprocal-only sources and separately grouped reciprocal force components are
  rejected before replacement.
- Native automatic box-safety selection is retained. The installed plugin's box
  restrictions still apply, including orthorhombic / minimum-size / NPT envelope
  constraints. No silent cutoff reduction or geometry alteration is performed.

## Scope and resume safety

Native alchemical/HREMD and RelocationMC are **not** implemented by this change.
Alchemical atom lists, lambda ladders, custom schedules and those protocol paths
are rejected before reading inputs or replacing forces.

Vanilla runs record `<stem>.backend.json` before sampling. On subsequent runs,
backend, dynamics, System/integrator definition and report interval must match.
Changing the requested total snapshot count is allowed. Initialization seeds are
not treated as Hamiltonian changes; the existing checkpoint-resume behavior is
retained. This does not certify checkpoint portability across plugin versions,
devices or runtimes: use a matching installation.

Use a **fresh output directory** when switching backend or LRC. Native runs refuse
pre-existing CSV/DCD/checkpoint outputs without identity metadata. Native-to-stock
switches are also rejected when the sidecar is present. Legacy stock output without
metadata keeps its historical resume behavior, without retroactively certifying it.
Do not delete or edit the identity sidecar to bypass a mismatch.

As before, vanilla automatically continues when matching DCD and checkpoint files
exist; its resume policy is not the HREMD `openmm.resume` option.
