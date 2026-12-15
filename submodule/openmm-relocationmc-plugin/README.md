# OpenMM RelocationMC Plugin

`RelocationMCPlugin` defines a force-free OpenMM protocol for relocating complete
labile molecules between a ligand-centred spherical region and bulk solvent. A
labile molecule may be a water, ion, or multi-site fragment. A move changes the
accepted molecule's coordinates and consistently rotates its internal velocity
field; particle count and force-field parameters remain unchanged.

Current release: `0.2.0`. Supported release stack: OpenMM `>=8.3`,
CUDA Toolkit `>=13.4`, CuPO runtime, and CuPO-enabled PerturbNonbondedPlugin `0.2.0`
(all strictly required).

Unless a source file states otherwise, this plugin is licensed under the
Creative Commons Attribution-NonCommercial 4.0 International License
(`CC-BY-NC-4.0`); see [LICENSE](LICENSE).

## Protocols

New `RelocationMC` objects default to `RelocationMC::Legacy` so upgrading the
plugin cannot silently reinterpret existing configurations. FELIS explicitly
selects `RelocationMC::MTM` (paired-pool multiple-try Metropolis) with
`setUseCavityBias(false)` and `setProtocolVersion(RelocationMC::MTM)`.

`Legacy` uses target-region anchor sampling, the prepared absolute orientation
table, and ordered first-success Bernoulli tests. Its reverse source partition
is a pre-move approximation, and it is not claimed to satisfy batch detailed
balance.

The `MTM` protocol implements paired-pool multiple-try Metropolis:

1. classify each real molecule and select a source molecule with
   `exp(+beta*s_D)/Z_S(x)`;
2. generate exactly `K=numCandidateSitesPerExchange` independent whole-box
   uniform anchors, each with an independent Haar-uniform rotation of the actual
   selected molecule's PBC-safe relative conformation;
3. classify, but never conditionally resample, every pose as inner or outer;
4. select one target-region pose by GPU Gumbel-Max with weight
   `exp(-beta*u_i)`, where `u_i` is its interaction with the common environment
   after removing `D`;
5. form the paired reverse pool by replacing the selected slot with the exact
   old pose and retaining every other slot, then compute `W_f` and `W_r`;
6. recompute every old target molecule's source score in the proposed state and
   include the selected molecule's `s_C=u_C+r(C)` to obtain exact `Z_T(y)`;
7. perform one final fail-closed acceptance test with

```
log r = log(g_r/g_f) + log Z_S(x) - log Z_T(y)
      + beta*(s_C-s_D) + log W_f - log W_r
      - beta*(DeltaU-(u_C-u_D)).
```

The common-environment part is `u_C-u_D`. Controlled Context-energy oracles
show that the current finite-grid PME Hamiltonian also contains
`isolatedReciprocalDelta=0.5*(r(C)-r(D))`; MTM therefore includes that value as
`energyResidual` in the last term. `r(pose)` is the isolated-molecule reciprocal
mesh contribution used by the historical full-grid source score, not the
coordinate-independent analytic Ewald self correction. The analytic Ewald
self, net-charge correction, and rigid zero-exception terms cancel separately.
See `docs/MTM_AUGMENTED_POOL_DERIVATION.md` for the augmented-state proof,
including the categorical selection ratio and cancellation of the common
whole-box/Haar proposal density. Consequently, MTM has no explicit `V_T/V_S`
factor.

Legacy still uses `K=candidateSites*60` when prepared orientations are enabled,
or `K=candidateSites` when disabled. MTM always uses one independently sampled
Haar orientation per anchor and therefore interprets the configured candidate
site count directly as `K`. Protocol, candidate count, orientation setting, and
OMM shadow mode are Context-construction properties; changing them requires
reinitialization.

### Explicit OMM shadow mode for CuPO parents

When the parent `PerturbNonbondedForce` uses the CuPO backend, direct
RelocationMC queries are rejected unless `setUseOMMShadowContext(true)` is set
explicitly before Context creation. Shadow mode maintains a persistent OMM/PME
query-only Context and uses ONLY OMM acceptance without an extra CuPO acceptance
correction; this is an uncorrected mixed-Hamiltonian approximation, not
CuPO-equilibrium-preserving MC. See `docs/OMM_SHADOW_CONTEXT.md` for details
and invariants.

### Accepted-molecule velocities

The production default rotates the accepted molecule's velocities with the same
rigid-body orientation change as its coordinates. For site masses `m_i`, source
velocities `v_i`, and the proper orthogonal source-to-candidate rotation `Q`,
the committed velocities are

```
V_COM = sum_i(m_i*v_i)/sum_i(m_i)
v_i'  = V_COM + Q*(v_i-V_COM)
```

Thus the moved molecule's total linear momentum and mass-weighted kinetic energy
relative to its COM are preserved. The COM velocity itself is not rotated or
resampled. Rejected proposals leave every velocity unchanged, and an accepted
proposal changes only the selected molecule's atoms.

All labile molecules must have identical topology and site ordering. Site
parameters use charge in elementary-charge units, sigma in nm, and epsilon in
kJ/mol. `setLabileMolReferencePositions()` supplies positions relative to the
candidate anchor point. `ligandAtoms` are atoms of one ligand used to define one
sphere centre: the CUDA implementation unwraps them relative to the first atom,
takes their geometric mean, then wraps the unique centre back into the box.
RelocationMC currently supports orthorhombic periodic boxes only; Context
creation, parameter updates, or runtime box changes reject triclinic boxes.

## Minimal API setup

```cpp
using namespace OpenMM;
using namespace OpenMM::RelocationMCPlugin;

RelocationMC sampler(300.0, 0.50, 100, 300);
sampler.setUseCavityBias(false);
sampler.setProtocolVersion(RelocationMC::MTM);
sampler.setRandomSeed(20260820);
sampler.setLigandAtoms(ligandHeavyAtomIndices);
sampler.setLabileMolSiteParameters({
    {-0.834, 0.315075, 0.635968},
    { 0.417, 0.0,      0.0     },
    { 0.417, 0.0,      0.0     }
});
sampler.setLabileMolReferencePositions({
    Vec3(0.0, 0.0, 0.0),
    Vec3(0.0757, 0.0520, 0.0),
    Vec3(-0.0757, 0.0520, 0.0)
});
for (const auto& water : exchangeableWaters)
    sampler.addLabileMol({water.oxygen, water.hydrogen1, water.hydrogen2}, water.oxygen);
system.addForce(new RelocationMC(sampler));
```

MTM requires orientations enabled and the environment-only exact-PME energy
path, so `setOrientationsEnabled(false)`, `setUseCavityBias(true)`, and
`setUseLegacyAsymmetricEnergies(true)` are rejected while MTM is selected.
Serialization schema v5 stores `protocolVersion` and `useOMMShadowContext`;
schema v2/v3 files always deserialize as `Legacy` with shadow mode disabled.

`ExchangeResult` records host steady-clock wall timings (`totalWallSeconds`,
`parentSyncSeconds`, `stateDownloadSeconds`, `stateUploadSeconds`,
`energyPreparationSeconds`, `kernelWallSeconds`, `shadowInnerWallSeconds`,
`parentCommitSeconds`) and `usedOMMShadowContext` in addition to proposal and
energy diagnostics.

## Python MC/MD example

`python/example_relocationmc_simulation.py` is an argparse-driven Simulation
example. It supports either a serialized PerturbNonbonded System + State with a
matching topology PDB, or a PDB + ForceField path that converts one standard
`NonbondedForce` into `PerturbNonbondedForce`.

```bash
python python/example_relocationmc_simulation.py \
  --system-xml system.xml --state-xml state.xml --topology-pdb topology.pdb \
  --ligand-resname LIG --labile-resname HOH \
  --labile-atom-names O,H1,H2 --reference-atom-name O \
  --exchange-frequency 1000 --candidate-count 300 \
  --steps 10000 --report-interval 1000
```

## Building and installing

CUDA Toolkit `>=13.4`, a CuPO runtime, and a CuPO-enabled
`PerturbNonbondedPlugin` installation are strictly required. Install
`PerturbNonbondedPlugin` first, then run the RelocationMC source installer.
Before configuring a build, it verifies `nvcc >= 13.4`, the CuPO runtime,
installed PerturbNonbonded public/internal headers and CuPO build config
(`PERTURB_NONBONDED_CUPO_ENABLED 1`), core library, CUDA plugin linked against
`libcupo`, and native shared-library dependencies:

```bash
../perturb-nonbonded-force/install.sh --cupo-runtime-dir /path/to/cupo
./install.sh --cupo-runtime-dir /path/to/cupo
```

Use `./install.sh --help` for custom prefixes, build directories, Python
locations, and explicit CUDA-test control. RelocationMC currently has only a
CUDA execution backend and strictly requires CuPO, so configuration and
installation fail early whenever CUDA `>=13.4`, CuPO, or a CuPO-enabled
PerturbNonbondedPlugin is unavailable.

For a manual build against installed dependencies:

```bash
cmake -S . -B build \
  -DOPENMM_DIR=/path/to/openmm \
  -DPERTURB_NONBONDED_INSTALL_DIR=/path/to/perturb-prefix \
  -DCUPO_RUNTIME_DIR=/path/to/cupo
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cmake --install build
```

## Release status and limitations

The CUDA backend depends on OpenMM CUDA implementation headers and on the
experimental CUDA-query interface of the same PerturbNonbondedPlugin release.
Test every supported OpenMM/CUDA combination before publishing binaries. The
current implementation supports one CUDA device, GPU PME, and orthorhombic
periodic boxes. It does not provide Reference, CPU, OpenCL, CPU-PME, or
multi-device execution.
