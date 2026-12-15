# Custom pair/exclusion optimization assessment

The safe sparse-dummy branch specialization has now been implemented and
benchmarked; see [SPARSE_DUMMY_OPTIMIZATION.md](SPARSE_DUMMY_OPTIMIZATION.md).
It preserves independent lambda weights, dummy semantics, REST2 and the existing
tail convention. The more invasive proposals below remain assessments only.

## Implemented first step

The common non-dummy predicate is now the first conditional `select()` branch:

```cpp
select((1-dummy1)*(1-dummy2), normalA, scA+scB)
```

At 1% dummy on the controlled MCL1 mixture, the eager main Custom pair kernel fell
from 67.38 to 57.19 µs (15.1%) and complete eager force evaluation improved 2.35%.
This is not native dispatch and does not remove the Custom exclusion overhead.

## Ranked remaining experiments

| Priority | Proposal | Why it may help | Required safety/lifecycle work |
|---|---|---|---|
| 1 | Ordinary-LJ **Custom-expression specialization** when there are no dummy atoms | Remove the dummy branch and endpoint-B dependencies; CuPO can discard unused prepared fields. Both pair and repeated exclusion evaluation may simplify. | Non-dummy pairs always use endpoint A, regardless of vdW lambdas. Detect later dummy/parameter updates and rebuild or fall back safely; keep the legacy tail unchanged. |
| 2 | Exact endpoint-specific Custom programs | At `(lambdaA_vdw, lambdaB_vdw)=(1,0)`, all pair LJ is ordinary A. At `(0,1)`, dummy-containing pairs use ordinary B, but non-dummy/non-dummy pairs still use A. | No approximate lambda thresholds. Program/layout changes require appropriate workspace and graph lifetime handling. Benchmark rebuild/cache amortization for changing schedules. |
| 3 | Locality-oriented ordering of Custom exclusion rows | Standard explicitly locality-sorts exclusions; Custom reads the caller's supplied order. Sorting may improve record locality and branch coherence. | Preserve the exact unique pair set/count, remap in current input order, and order writes before readers. Input-index locality need not equal CuPO spatial locality; measure rather than assume. |
| 4 | Native `CUPO_PAIR_STANDARD` dispatch for truly ordinary subcases | Access native ordinary-LJ packing and specialized pair/cancellation paths. | More invasive: three-float native packing, synchronized charges, own workspaces/graphs, and fixed-topology rules. A changed input-index exclusion pair set requires rebuilding Standard DSpace. |
| 5 | Explicit prepared-field/global rewrites, only after profiling | A simpler representation might alter payload or generated instruction cost. | CuPO already hoists and simplifies many expressions. Compare actual prepared byte size and machine-code/counters, not source appearance. Recheck rounding and edge cases. |

**Next recommendation:** benchmark the no-dummy ordinary-A **Custom** program
before introducing native dispatch. It is the smallest targeted way to reduce
the general-expression overhead in the existing MCL1 baseline. It does not,
however, predict performance for actively alchemical dummy systems.

## Confirmed behavior versus hypotheses

| Source-confirmed | Not established |
|---|---|
| `select(mask, a, b)` conditionally evaluates branches and derivatives | That normal pairs currently execute both soft-core branches |
| Particle-only preprocessing, unused-field removal, integer-power sharing and inverse-distance reuse are documented | That manually supplying sqrt-epsilon or rewriting powers necessarily saves work |
| Both historical main kernels reported 48 registers/thread | Equal instruction count, occupancy, memory traffic or bottleneck |
| Custom cancellation reevaluates the same generated evaluator with pinned arithmetic | That exclusion row ordering explains all of its native-performance gap |
| Standard copies/sorts topology at creation; Custom borrows the live array | The native private locality-ordering algorithm or a guaranteed equivalent caller-side sort |

The supplied binary does not expose the prepared-field map/source. A 24-byte
payload alone does not identify exactly which transformed fields it contains.

## Avoid these tempting but unsafe shortcuts

- Do not replace `select` by multiplying an inactive branch by zero: `0*Inf` and
  `0*NaN` are not safe. Keep zero-epsilon/zero-weight guards.
- Do not replace `sqrt(eps1)*sqrt(eps2)` with `sqrt(eps1*eps2)` without changing the
  supported range: the intermediate product can overflow or underflow.
- Do not normalize independent lambdas, clamp distance, change the tail law, or
  map the entire `(0,1)` system to endpoint B.
- Do not blindly rewrite the soft-core denominator as `v/(1+c*v)` with
  `v=(sigma/r)^6`: v can overflow near overlap even when the original softened
  expression remains finite. Zero sigma is also supported.
- Do not assume “native ordinary bulk + sparse custom delta” is a drop-in fast
  path. The public cell-list/DSpace API has no interaction-group/subset traversal
  switch, so a second Custom force can still traverse all pairs. More seriously,
  subtracting divergent ordinary LJ terms to recover finite soft-core energy can
  produce overflow or `Inf-Inf`; exact native-versus-custom cancellation is not
  guaranteed.

Keep the recognizable full unsplit Coulomb expression plus its matching lattice
term so CuPO can retain its stable short-range Coulomb fusion.

## Validation before adopting any proposal

1. All dummy combinations; no-dummy, exact A and B endpoints with deliberately
   different non-dummy A/B LJ; independent/negative lambdas; zero epsilon, sigma
   and REST2; near-overlap and excluded coincident cases.
2. Independent energies/derivatives, forces and finite differences; energy-only,
   force-only and combined requests; direct/reciprocal groups; tails on/off.
3. Parameter and schedule edits that invalidate eligibility; verified atom
   reorder; orthorhombic/triclinic boxes; Ewald/Prolate; graph on/off.
4. Matched unprofiled MCL1/active-alchemical timings and separate pair/cancellation
   profiles. Record total step latency: overlapping kernel-duration differences
   are not additive speedup forecasts.

GPU charge preparation should mainly help **changing-charge workloads**. The old
frontend already avoided per-particle charge preparation on unchanged MD steps,
so this patch alone should not be advertised as closing the fixed-lambda native
throughput gap. It also does not change dense reciprocal policy or bonded overlap.

## Source references

- Local Hamiltonian: `platforms/cuda/include/CupoPerturbModel.h`, `ljExpression()`.
- [CuPO compiler/selection contract](../../../cupo/plugins/openmm/NATIVE_LJ_EXPRESSIONS.md), lines 180–210 and 222–229.
- [Standard packing and immutable Custom descriptor](../../../cupo/include/cupo/pair.h), lines 21–63 and 92–95.
- CuPO SDK `include/cupo/dspace.h`: topology and exclusion-weight contracts.
- CuPO SDK `include/cupo/expression.h`: device preparation and opaque layout contracts.
- External Nsight profiling reports (archived outside this repository): profiles demonstrate a custom-path cost, not its complete internal decomposition.
