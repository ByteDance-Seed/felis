# CuPO component-graph implementation and verification

## Implemented behavior

`PERTURB_CUPO_CUDA_GRAPH=1` (default) enables a per-Context `CupoGraphExecutor`.
`=0` uses the original sequential eager CuPO calls. Set the environment before
Context construction/reinitialization. The user force, lambda/REST2 API and XML
format are unchanged. Neither mode changes the pair expression, mesh planning,
full-support convolution, exclusions or correction terms.

The executor:

- Owns three nonblocking streams, synchronization events and a bounded graph
  cache, with no global GPU-resource state.
- Captures separate variants for forces, energy, direct and reciprocal flags
  (nine active combinations). It waits for 50 initial evaluations and two
  evaluations of a variant before capture; warmup already overlaps DSpace/KSpace.
- Orders cell-list production before both consumers and joins all producers
  back onto OpenMM's stream before downstream force consumers.
- Invalidates conservatively on parameter/reorder updates and device-storage
  changes. Accepted box updates and cell-grid band crossings use CuPO's fixed
  envelope and device-box contract, refreshing influence outside capture.
- Leaves host lambda preparation, uploads, box checks, energy downloads and
  self/background/tail corrections outside the graph.
- Fails closed on capture/execution errors; it does not silently continue after
  partial work. All graph executions are drained and destroyed before their
  borrowed CuPO/cuFFT workspaces/modules are destroyed.

`PERTURB_CUPO_GRAPH_TRACE=1` emits JSON lines prefixed `PERTURB_CUPO_GRAPH`.
The teardown `summary` includes `enabled`, `captures`, `replays`, `eager`, and
`invalidations`. Short contexts can legitimately finish without capture.
Switch values other than exactly `0` or `1` are rejected.

This is **component**, not whole-step, capture. MCL1's CMAP and physical
CustomBondForce replacements remain present. Stock and NVIDIA integrators and
barostats remain usable. This version does not implement the native frontend's
additional bonded/nonbonded overlap hooks, compact convolution or specialized
ordinary-LJ pair path.

## Environment and provenance

- Two NVIDIA L20 GPUs (driver 535.261.03 with CUDA 13.2 forward-compatibility
  driver for the supplied runtime).
- OpenMM `8.4.0.dev-4768436`, matched NVIDIA 0.3.4 build, CuPO ABI 27,
  CUDA 13.2 toolkit, isolated compatible glibc/libstdc++ loader.
- Baseline source revision: `6e164abf59ef51cee704b081b41bd165eb73a71f`.
  Tests ran on the graph implementation staged on top of that revision.
  Numerical/performance evidence records the actual built CUDA library SHA-256;
  the performance metadata explicitly marks the then-uncommitted source dirty.
- No modifications to NVIDIA/OpenMM/CuPO vendor sources or Hamiltonian parameters.

## Numerical regression: PASS

Three host tests passed: model, expression and serialization.

The final CUDA matrix passed **16/16 configurations**:

```text
2 physical GPUs × 2 splittings (Ewald/Prolate)
                × 2 precisions (single/mixed)
                × 2 outer graph settings (off/on)
```

Each binary invocation also runs paired fresh graph-on/off Context scenarios,
independent of the outer setting. These compare 1,240 State samples between
modes: 552 for global parameters, 552 for replica schedules/tail corrections,
and 136 for the force-independent-kinetic-energy/reordering scenario.

Coverage includes:

- Existing stock-PME/independent-soft-core oracle and finite-difference checks.
- Warmup, capture, replay and repeated same-state queries.
- All nine active graph keys (trace-verified): force-only, **true energy-only**,
  force+energy, each for direct, reciprocal or both; unselected groups/no-output
  queries are also exercised.
- Independent charge/LJ lambdas, REST2, out-of-order replica changes, revisiting
  old states, endpoint/dummy/REST2 particle updates and volume-dependent tails.
- Tilt-only and volume changes, box restore and spatial coordinate permutation.
- A confirmed OpenMM atom reorder: a zero-energy cutoff interaction activates
  OpenMM's reorder machinery; equivalent particles exchange spatial locations;
  a test listener fires and the atom permutation is verified to change. Paired
  post-reorder states verify that remapped records, weights and exclusions agree.
- Seeded short Verlet trajectories and repeated Context construction/destruction.
- Invalid graph/trace strings and existing unsupported-configuration rejection.

The energy-only scenario deliberately uses CustomIntegrator with force-independent
kinetic energy. Verlet energy requests also request forces internally, so a
Verlet-only test would not establish energy-only graph coverage.

Paired tolerances are much tighter than the stock-PME approximation check:
force relative RMS <1e-5, with per-component checks; positions and velocities
are separately checked. All nine active keys captured in every final matrix log.

## MCL1 graph-on/off dynamics: PASS

**36/36 runs passed**: six dynamics combinations × graph off/on × three repeats.
All use Perturb/CuPO Prolate, 20,303 particles, mixed precision, 0.9 nm cutoff,
no tail, the same saved initial state, 300 K, friction 1/ps, 2 fs timestep,
constraint tolerance 1e-5, COM removal every 100 steps, and box safety 1.2.
NPT uses 1 bar with a volume proposal every 25 steps. There is only one barostat
and no duplicate COM remover with NVIDIA integration.

Each fresh Context runs 1,000 warmup + 10,000 timed steps (20 ps timed). Timing
is one `integrator.step()` block plus final energy synchronization, excluding
setup, reference evaluation, trajectory output and barostat probes. Pair order
reverses between repetitions and overall case order rotates. MD runs on GPU 0;
reference snapshots run separately on GPU 1, outside timing.

Mean throughput ± sample standard deviation, ns/day:

| Ensemble | Integrator | Barostat | Graph off | Graph on | Throughput gain |
|---|---|---|---:|---:|---:|
| NVT | OpenMM | None | 1019.6 ± 1.8 | 1130.7 ± 6.5 | 10.9% |
| NVT | NVIDIA | None | 1292.0 ± 6.9 | 1613.2 ± 27.6 | **24.9%** |
| NPT | OpenMM | OpenMM | 858.5 ± 14.0 | 942.2 ± 16.2 | 9.7% |
| NPT | NVIDIA | OpenMM | 1048.3 ± 7.2 | 1246.2 ± 13.3 | 18.9% |
| NPT | OpenMM | NVIDIA | 929.3 ± 7.8 | 1023.0 ± 7.2 | 10.1% |
| NPT | NVIDIA | NVIDIA | 1183.6 ± 2.9 | 1460.4 ± 3.2 | **23.4%** |

All 18 graph-enabled Contexts reported >10,000 replays; all 18 disabled Contexts
reported zero captures/replays. Whole-step integrator graph counters remained
zero, as expected for this system.

44 snapshots agreed with stock PME at reference tolerance 1e-6:

- Maximum relative nonbonded force RMS error: **1.9737e-4**.
- Maximum absolute nonbonded energy difference: **1.6044 kJ/mol**.
- Maximum observed relative constraint error: **5.0072e-6**.
- Endpoint/probe temperatures: **298.02–304.77 K** (not a time-averaged distribution).
- All eight first-repetition NPT configurations exercised accepted and rejected
  proposals in separate 40-move probes. Graph off/on accepted counts matched:
  stock/stock 17, NVIDIA/stock 14, stock/NVIDIA 16, NVIDIA/NVIDIA 14.

The simulation benchmark is a non-alchemical baseline. Active alchemical
semantics are covered by the numerical suite, not by a full MCL1 lambda sweep.
Short trajectories establish interoperability, not equilibrium sampling or
long-run ensemble equivalence. Individual timing windows are about 1–2 seconds;
the three-repetition measurement is not an exhaustive hardware characterization.

## Independent GPU profiling: PASS

A separate 1,000-step post-warmup Nsight Systems capture, with CUDA graph-node
tracing, recorded **1,001 component graph launches** (including final energy
work), multiple execution streams, and approximately **29.72 µs/step of overlapping
kernel time** (kernel-duration sum minus time-interval union).

Ordinary launch API calls fell to about three per MD step plus a graph launch,
versus roughly seventeen eager calls in the prior profile. These include
integrator/other work outside the captured component. Profiled timings are not
used as benchmark rates, and overlap statistics are not additive speedup claims.

The graph optimization improves performance but does **not** close the entire
native gap: the preceding matched native test reached ~2,279 ns/day at box safety
1.0 (~2,238 at safety 1.2), versus graph-enabled Perturb's ~1,613. The custom
pair/exclusion path and missing further frontend optimizations still matter.

## Compute Sanitizer: memory accesses PASS; full leak check NOT CLEAN

Compute Sanitizer 2026.1.1 `memcheck --leak-check no --error-exitcode 99` ran the
full CUDA suite in mixed precision for both Prolate and Ewald. Both exited 0
with **ERROR SUMMARY: 0 errors**, covering eager and captured work.

Full leak checking was also attempted and is explicitly **not reported as a
pass**. The full Prolate suite completed its numerical assertions but exited 99
with 134,378,108 bytes / 11,900 allocation reports at Context teardown. Reported
stacks include OpenMM CudaArray and stock PME/cuFFT allocations, not just Perturb.

A separate valid-lifetime control constructed, ran, and explicitly destroyed two
MCL1 Contexts, without intentional rejected configurations:

| Control | Reported bytes | Reported allocations |
|---|---:|---:|
| Stock OpenMM only | 19,183,656 | 18 |
| Perturb graph off | 5,247,688 | 16 |
| Perturb graph on | 5,247,688 | 16 |

Thus this check found no incremental reported allocation leak from enabling the
graph module, but it does not certify the stack leak-free. Stock-only runs also
reported handled `cuModuleLoad` file-not-found probes (kernel-cache lookup),
separately from the allocation counts. Full leak findings are retained for
upstream/runtime investigation; no leak suppressions or dependency patches were
used. An initial lifetime-control script error was corrected before these final
controls; only the corrected `memcheck-controls-v2` runs support this table.

## Reproduction and evidence

With a compatible OpenMM/CuPO/CUDA runtime and two GPUs, build normally and run:

```bash
ctest --test-dir "$BUILD" -R 'TestCupoPerturb|TestSerialize' --output-on-failure
for device in 0 1; do
  for graph in 0 1; do
    for split in ewald prolate; do
      for precision in single mixed; do
        CUDA_VISIBLE_DEVICES=$device PERTURB_CUPO_CUDA_GRAPH=$graph \
          PERTURB_CUPO_GRAPH_TRACE=1 PERTURB_CUPO_SPLITTING=$split \
          "$BUILD/platforms/cuda/tests/TestCudaCupoPerturbNonbondedForce" "$precision"
      done
    done
  done
done
```

Full external verification artifacts (archived outside this repository) cover:

- 16-case GPU matrix logs, binary hashes, and validation summaries covering all
  nine active graph keys.
- 36-run MCL1 dynamics/performance matrix (6 dynamics combinations × graph off/on
  × 3 repeats), 44 reference comparisons, and eight NPT state XML files.
- Nsight Systems launch/overlap profiles and Compute Sanitizer memory-access logs
  for both Prolate and Ewald mixed suites.
