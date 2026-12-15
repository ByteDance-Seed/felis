# Per-force OMM / CuPO backend selection

## API

```python
from PerturbNonbondedPlugin import PerturbNonbondedForce

force = PerturbNonbondedForce()
assert force.getBackend() == PerturbNonbondedForce.OMM
force.setBackend(PerturbNonbondedForce.CuPO)
# Configure particles, schedules, PME enum, cutoff and exception convention,
# then add the force to a System and create a CUDA Context as usual.
```

Equivalent C++:

```cpp
force.setBackend(PerturbNonbondedForce::CuPO);
```

There is one API library and one CUDA implementation library. Both restored
OMM and CuPO kernels are built into the latter. There is no process-wide
backend environment variable and no second competing force factory to load.
The switch does not select the dynamics implementation: OpenMM/NVIDIA integrator
and barostat selection remains independent.

## Dispatch and lifetime

```text
PerturbNonbondedForce.backend (OMM by default)
                  |
       ForceImpl snapshots backend at Context construction
                  |
       +----------+----------------------------------+
       |                                             |
CalcPerturbNonbondedForce              CalcCupoPerturbNonbondedForce
       |                                             |
Original CUDA/PME kernels                       CuPO kernels
(restored from d69fc37)              (GPU charges, graph replay, Prolate/Ewald)
```

Separate registered kernel names prevent a factory selection for one force
from globally replacing the other. Tests cover separate simultaneous Contexts
and two differently selected forces in one CUDA System. This does not remove
other restrictions of either backend, such as CuPO's single-device Context.

`setBackend()` modifies Force configuration, not a live Context. To switch an
existing Context:

```python
force.setBackend(PerturbNonbondedForce.CuPO)
context.reinitialize(preserveState=True)
```

Until reinitialization the existing Context keeps its previous backend.
`updateParametersInContext()` throws a clear reinitialize-required error if the
requested backend differs from that Context's backend. Both directions of
reinitialization are tested with direct Context lambdas and replica schedules.
This is not a guarantee that saved binary checkpoints can be loaded across
backends or library versions. Do not treat checkpoints as a portable System XML.

## Compatibility rules

| Object/input | Backend selection |
|---|---|
| New force with no setter | OMM |
| New XML version 6 | Required, validated `backend` attribute |
| Historical XML versions 1-4 | OMM |
| Earlier CuPO-only XML version 5 | CuPO |
| Invalid backend value | Exception; no silent fallback |
| CuPO on an unsupported platform/settings | Rejected; never routed to OMM |

The backend is preserved in force/System XML and OpenMM deepcopy. Old compiled
API libraries, CUDA plugins and Python extension modules must not be mixed:
rebuild/install them together. The Python binding now qualifies OpenMM Context
arguments correctly for parameter updates and PME-parameter queries.

Selecting CuPO does not automatically change cutoff, tail correction, exception
periodicity, method enum, precision or any lambda. Configure these explicitly
according to the CuPO restrictions in the README. Numerical differences between
original PME and CuPO Prolate, including documented background/correction
conventions, remain intentional; the API switch does not make their numerical
approximations identical. No whole-step MD graph support is added by this change.

When built with `-DNONBONDED_ENABLE_CUPO=ON` (the default), the dual-backend
CUDA plugin requires a matching CuPO runtime library (ABI27 or ABI32) to build
and load, including when selecting OMM. For a CuPO-free OMM-only CUDA build
(compatible with CUDA 12.x), configure with `-DNONBONDED_ENABLE_CUPO=OFF`.
CuPO binaries remain external and are not committed to this repository.

### FELIS migration

An earlier FELIS adapter selected CuPO by importing a CuPO-only package. With
the unified plugin, the force construction must now explicitly use:

```python
perturb_force.setBackend(
    PerturbNonbondedForce.CuPO if use_cupo else PerturbNonbondedForce.OMM
)
```

The earlier `CUPO_BACKEND` package marker is not a substitute for setting the
force backend. Load the unified CUDA plugin using the normal OpenMM plugin
installation/loader. Do not install the old standalone OMM/CuPO-only CUDA
plugins alongside this one. This commit changes the plugin repository only;
it does not silently update a separate FELIS checkout or benchmark environment.

## Validation (2026-11-18)

Built in Release mode against the existing OpenMM 8.4 / CUDA 13.2 compatibility
runtime, CPython 3.11 and SWIG 4.4.1. GPU tests used two NVIDIA L20 devices; tests
ran on logical device 0. Runtime compatibility libraries are not committed.

| Check | Result |
|---|---|
| C++ force serialization | Both backends with cache enabled/disabled, invalid enum, XML v4/v5/v6 migration and missing/invalid v6 backend pass |
| Host CuPO model/expression | Pass, including 2,560 expression energy/derivative cases |
| C++ backend selection, single/mixed | Pass: simultaneous OMM/CuPO Contexts, direct/cached lambda updates, particle updates, OMM -> CuPO -> OMM reinitialization, 100-step integration |
| Python API tests | Six tests pass: default/invalid backend, XML/deepcopy, historical XML, same-System mixed backends, update guard/reinitialize, PME query binding, OMM double precision and CuPO double rejection |
| Existing CuPO CUDA suite | Eight configurations pass: Ewald/Prolate x single/mixed x graph off/on |
| Real protein preflights | TYK2/MCL1/PTP1B x OMM/CuPO: all six pass three initial lambda-state energy/force checks plus 100 NPT steps |

Real-system checks use the complete 80/96/96-state ladders from the earlier
protein benchmarks. Relative to the separately built pre-switch implementations,
CuPO's nine tested initial energy and force arrays were identical. OMM's
maximum initial energy difference was about 1.25e-4 kJ/mol and maximum relative
force RMS difference below 4.9e-8. These are backend-preservation checks, not
OMM-versus-CuPO solver equality. Long HREMD performance was not rerun for this
API change; do not relabel the earlier benchmark as a new dual-build timing.

Reproduce source-level tests with the same supported runtime:

```bash
cmake --build build --parallel
ctest --test-dir build --output-on-failure
# For the existing CUDA suite, additionally run with
# PERTURB_CUPO_SPLITTING=prolate and PERTURB_CUPO_CUDA_GRAPH=0/1.

# Use freshly built/installed Python bindings, not the source-only package.
export PERTURB_PLUGIN_LIBRARY=/absolute/build/platforms/cuda/libPerturbNonbondedForceCUDA.so
python -P python/test_backend_selection.py
```

The standalone C++ CUDA tests register only the linked CUDA platform rather than
loading all optional OpenCL/CPU plugins into a process already linked to CUDA.
One early harness run computed correct results but aborted on global-library
teardown; restricting the harness to the CUDA platform fixed clean process exit.
This is not a claim of a full leak/sanitizer audit.

## Naming compatibility

`OMM` is the canonical backend name (`0`); `Legacy = OMM` remains available for old callers. `CuPO` remains `1`. Historical backend XML values are unchanged. This rename does not turn the Perturb force into stock OpenMM NonbondedForce, and does not rename the distinct RMC Legacy proposal protocol.

CuPO RMC is available only through the explicit, uncorrected [OMM shadow mode](../../openmm-relocationmc-plugin/docs/OMM_SHADOW_CONTEXT.md). Direct CuPO particle queries remain unsupported.
