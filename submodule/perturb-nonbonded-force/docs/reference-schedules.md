# Reference lambda-schedule compatibility

With `enableEnergyConstantCache(True)`, Reference now accepts the same
`setLambdaSchedules(...)` and sole `replica_id` input protocol as CUDA. It evaluates
these parameters using the existing Reference force equations; this does not add a
Reference performance-cache guarantee or modify CUDA kernel code.

With caching disabled, the existing six individual lambda/rest2 global parameters
continue to work. The Reference kernel refreshes schedule metadata on parameter
updates, recognizes vdW-only changes, and rejects nonfinite, non-integer, or
out-of-range `replica_id` values with `OpenMMException` before indexing a schedule
(leaving state intact so subsequent valid indices evaluate cleanly). The Python
SWIG declarations use the imported `OpenMM::Context` input type for updates and
PME queries (Context is not an output).

## Regression checks

The regressions are wired into CTest with separate CPU-only Reference and CUDA
comparison groups so CPU builds run Reference tests standalone while GPU gates
must execute the CUDA comparison tests:

```bash
# CPU-only Reference gate (native C++ + Python Reference tests, no CUDA required)
ctest --test-dir build -L Reference --output-on-failure
python3 -m pytest -v -m "not cuda" perturb_nonbonded_force/python/tests/test_reference_schedules.py

# Mandatory GPU / CUDA comparison gate
ctest --test-dir build -L CUDA --output-on-failure
python3 -m pytest -v -m "cuda" perturb_nonbonded_force/python/tests/test_reference_schedules.py
```

The public-API tests cover analytical legacy energy, scheduled/legacy equality,
Reference/CUDA agreement including vdW-only windows, decoupled zero energy,
particle updates, typed Context getters, invalid replica indices (out-of-range,
fractional, `NaN`, `±Inf`), and recovery to valid indices after an exception.
Tolerances are 1e-6 kJ/mol for Reference and 1e-3 kJ/mol against CUDA.

The topdownff H20 validation additionally covers neutral/ionic systems, frozen
OPC3, Cl/Br/I 2fd sites, aromatic-N 3fad sites, both profiles, shared-lambda 1-4
Coulomb, all four SFE endpoints, and the mandatory formal-contract checks.

## Isolated build boundary

Build against OpenMM 8.5.1 and SWIG 4.1.0 from the `main` branch. Main already
contains the typed `OpenMM::Context` SWIG declarations; this patch preserves that
interface without changing it.

Install the matching core, Reference, OMM CUDA implementation and Python wrapper
into a **new prefix**. Main has a different public API from the old dockerfile
build: do not mix its wrapper or Reference library with that build's core/CUDA.
Explicitly configure `-DNONBONDED_ENABLE_CUPO=OFF` and
`-DNONBONDED_BUILD_CUDA_LIB=ON`; the existing OMM backend is selected by default.
No CuPO SDK/runtime is needed. This patch does not change CUDA source code.

Select the isolated prefix using `OPENMM_PLUGIN_DIR`, `PYTHONPATH` and
`LD_LIBRARY_PATH` before importing OpenMM. Record the main base commit, patch,
loaded paths and binary hashes in the build manifest. Keep every original
prebuilt package and image unchanged. The previous dockerfile-based overlay's
validation is historical evidence only, not validation of this main-based port.
