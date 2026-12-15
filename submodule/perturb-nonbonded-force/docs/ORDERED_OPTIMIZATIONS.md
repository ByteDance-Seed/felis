# Ordered optimization results after the zero-dummy baseline

## Scope and baseline

This document records a **valid full-system, zero-dummy Custom-pair benchmark**
and subsequent optimizations evaluated in order. The source baseline is `c030c0f`,
tested on two NVIDIA L20 GPUs using matched OpenMM 8.4 / CuPO 0.3.4.

The MCL1 audit checked every particle (20,303, all non-dummy), all masses and
19,059 constraints, every exclusion (31,053), all 6,354 nonzero physical 1–4
replacements, and unchanged bond/angle/torsion/CMAP definitions. A separate
profile verified exactly 1,000 `cupo_custom_piece_4_inline24_f` launches for 1,000
MD steps; no Standard pair kernel was present.

Baseline NVT, NVIDIA LangevinMiddle, 300 K, 2 fs, COM100, cutoff 0.9 nm,
Prolate, mixed precision, box safety 1.2, no LJ tail, five repetitions of
2,000 warmup + 30,000 timed steps:

| Backend | Mean ns/day | Sample SD |
|---|---:|---:|
| Perturb Custom, graphs off | 1297.8 | 5.1 |
| Perturb Custom, graphs on | 1607.2 | 13.0 |
| Native 0.3.4 Standard, graphs on | 2232.5 | 34.9 |

The native control uses automatic compact reciprocal policy, unlike the
full-support Custom baseline. It is a complete frontend comparison, not a
numerically identical reciprocal backend ablation.

## Decisions, in order

| Step | Experiment | Outcome | Production decision |
|---|---|---|---|
| 1 | Native ordinary pairs + masked sparse soft-core traversal | No subset/interaction-group traversal in the supplied public CuPO cell-list/DSpace ABI; runtime core source unavailable | Blocked by core capability. No unsafe subtraction workaround |
| 2 | Canonical input-index ordering of Custom exclusion rows | 1299.4 ns/day eager, 1617.0 graph-on versus 1297.8/1607.2 baseline; roughly +0.1%/+0.6%, with inter-run variability | Not adopted: no compelling measured benefit |
| 3 | Defer the force-only CuPO completion join until after OpenMM bonded work | Same binary, overlap off/on: **1610.7 ± 23.0 → 1713.6 ± 14.6 ns/day** (+6.4%) | Adopted with strict compatibility guard and explicit off switch |
| 4a | Full-support compact convolution and compact-compatible mesh | **1719.6 ± 12.0 ns/day** on top of overlap; force RMS up to 2.187e-4 | Not adopted: small gain and changed mesh resolution |
| 4b | Automatic compact Prolate policy, including radial cutoff | **1760.2 ± 6.3 ns/day**; force RMS up to 2.337e-4 | Experimental only: intentionally truncates nonzero Fourier tails; not enabled by default |

Steps 2 and 4 are retained as isolated experimental source/build directories,
not silently folded into production. Only Step 3 changes production execution.
The main Custom expression, exclusion topology, reciprocal mesh/support and
energy correction laws remain unchanged in that adopted change.

## Step 1: why this needs a core extension

`cupo_pair_desc` selects one evaluator/layout. `cupo_cell_list_execute()` takes
all positions and parameter records. `cupo_dspace_execute()` exposes no pair
mask or interaction-group argument. The sparse-dummy conditional expression
still visits the neighbor pairs in one traversal.

A second force with `softcore - ordinary` is not a safe substitute: ordinary LJ
can diverge where the requested soft-core interaction remains finite, causing
`Inf-Inf` or fixed64 overflow. Native/Custom cross-path cancellation is not
promised to be bitwise. A core-supported masked traversal would be required.

## Step 2: exclusion ordering trial

The candidate preserved the exact logical pair set and remapped it after
OpenMM reordering:

```cpp
for (size_t i = 0; i < exclusions.size(); i += 2) {
    int a = inverse[exclusions[i]], b = inverse[exclusions[i+1]];
    pairs.emplace_back(std::min(a,b), std::max(a,b));
}
std::sort(pairs.begin(), pairs.end());
```

Custom DSpace borrows this live topology, so sorting is API-permitted. But its
input-index order is not necessarily the private spatial order. The measured
end-to-end improvement was too small to justify adopting the extra host work.
This does not rule out a better core-level exclusion scheduler/evaluator.

## Step 3: implemented deferred force join

### Before

```text
OpenMM stream: clear → launch CuPO → wait CuPO → bonded → force consumers
CuPO streams:              [cell / direct / reciprocal]
```

### After, when compatible and force-only

```text
OpenMM stream: clear → launch CuPO → bonded → post-hook wait → force consumers
CuPO streams:              [cell / direct / reciprocal]
```

OpenMM 8.4's `CudaCalcForcesAndEnergyKernel::finishComputation()` enqueues bonded
and native-nonbonded utility work **before** force-post callbacks, then performs
virtual-site force distribution and energy reduction **after** them. This is the
ordering boundary used by the optimization.

The component still records its completion event. Only placement of the caller
stream's wait changes:

```cpp
cudaEventRecord(outgoing, origin);
pending = true;
if (energy || !deferredJoin)
    finishPending(caller);
```

The Context-owned post callback joins outstanding force work:

```cpp
double computeForceAndEnergy(bool, bool, int) override {
    if (auto alive = graph.lock())
        alive->finishPending(reinterpret_cast<cudaStream_t>(cu.getCurrentStream()));
    return 0;
}
```

`finishPending()` enqueues `cudaStreamWaitEvent(caller, outgoing, 0)`, not a host
synchronization. A failed join poisons the executor and requires Context
reinitialization. The weak pointer prevents callbacks retaining released CuPO
resources or referencing a destroyed Force kernel. Teardown drains private
streams before freeing graphs, workspaces, module code or charge storage.

### Compatibility and fallback

- `PERTURB_CUPO_BONDED_OVERLAP=1` by default; `0` restores the original immediate join.
- Only graph-mode force-only evaluations defer. Energy evaluations and graph-off
  execution retain their original order.
- Only exact known additive force types are accepted: PerturbNonbondedForce,
  HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce, CMAPTorsionForce,
  CustomBondForce, CustomNonbondedForce and CMMotionRemover.
- Existing force-post callbacks at initialization disable deferral. Unknown
  forces/subclasses and barostats also disable it. This is conservative, not a
  claim that all other force types are fundamentally incompatible.
- `PERTURB_CUPO_GRAPH_TRACE=1` emits `PERTURB_CUPO_OVERLAP` eligibility/request/
  actual-enabled records.
- No public Force API or CuPO binary ABI change is required.

### Validation

The adopted guarded code passed all 16 GPU configurations (two L20s × graph
on/off × Ewald/Prolate × single/mixed). The test suite includes an explicit
same-graph-mode comparison with deferred joining off/on, covering energy,
forces, positions and velocities; all nine graph keys were observed. Invalid
boolean settings are rejected. Existing charge/schedule/REST2/update/reorder
and finite-difference tests remain in the matrix.

A separate complete NVIDIA dynamics matrix covers stock/NVIDIA integrator and
barostat combinations; barostat-containing systems use the conservative
immediate-join fallback. Both Prolate and Ewald mixed suites passed Compute
Sanitizer memory-access checks with zero errors. Leak checking was disabled;
no clean full-leak-check claim is made.

Additional checks:

- All five corresponding zero-dummy final-state summaries were identical with
  deferred joining off/on (energies, temperature, box and constraint metrics).
- Adding a zero-energy CustomExternalForce (an intentionally unrecognized type)
  disabled deferral; energy, forces and positions after 100 steps were identical
  to the compatible system.
- Paired 1,000-step Nsight captures verified 1,000 Custom force-kernel calls in
  each mode. Bonded-kernel intersection with the union of CuPO kernel intervals
  changed from **0 to 6.375 µs/step**. This is observed overlap, not an additive
  speedup forecast or a claim that every pair kernel overlaps bonded work.

## Step 4: reciprocal policy is an accuracy decision

The candidate used CuPO's public `cupo_kspace_plan_compact_mesh()`, then either
explicit full support or `cupo_kspace_configure_convolution_auto()` and tuning.
MCL1 selected a 40³ mesh instead of the baseline 42³.

Full support retains all influence coefficients at the selected mesh. Automatic
Prolate mode zeros modes for `2*pi*cutoff*|k| > 10.75`, intentionally dropping
nonzero tails; mode crossings as the box changes may introduce finite energy
jumps. Ewald's automatic policy remains full support. Consequently the modest
extra speed is not a physics-neutral reason to change the default.

Both NVT candidates passed whole-system and nonbonded stock-PME comparison
thresholds. The automatic candidate selected compact for all three output modes,
with mesh 40³ and support (13,13,13); the explicit full-support trial used (20,20,20).
Automatic mode also passed the full mixed-Prolate numerical suite (including
alchemy, schedules, box changes, graph parity and reorders) and six NVIDIA
integrator/barostat NPT runs. Its eight NPT reference comparisons had maximum
relative force RMS 2.386e-4 and energy error 9.181e-5 kJ/mol/atom; each graph mode
exercised 14 accepted and 26 rejected moves in a separate 40-move probe.

These checks do not establish long-run ensemble equivalence or validate every
lambda, box and tolerance; the production backend remains dense/full-support.
The extra roughly 2.7% throughput in this NVT trial is not sufficient reason to
silently introduce a discontinuous reciprocal truncation policy.

## Evidence and reproduction

External benchmark logs, Nsight traces, and Compute Sanitizer outputs for Steps 1–4
were archived outside this plugin repository during L20 validation. To reproduce the
in-repo GPU parity tests for Step 3 (deferred bonded overlap), run
`TestCudaCupoPerturbNonbondedForce` with `PERTURB_CUPO_BONDED_OVERLAP=0` and `=1`
across `ewald`/`prolate` and `single`/`mixed` precisions.
