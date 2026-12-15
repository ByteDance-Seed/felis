# Sparse-dummy custom-pair optimization

## Result

The direct-space expression now makes the common non-dummy/non-dummy case the
selected branch. CuPO evaluates `select()` conditionally, including its radial
derivative, so the A/B soft-core expressions execute only for pairs touching at
least one dummy particle.

For dummy fraction `f`, the expected fractions before spatial correlations are:

```text
ordinary endpoint-A pairs = (1-f)^2
soft-core pairs           = 1-(1-f)^2
```

At `f=1%`, approximately 98.01% of candidate pairs take the ordinary branch and
1.99% take the soft-core branch.

## Exact code change

Previous equivalent expression:

```cpp
"select(dummy1+dummy2,scA+scB,normalA);"
```

Optimized expression in `platforms/cuda/include/CupoPerturbModel.h`:

```cpp
// The overwhelmingly common non-dummy/non-dummy path is the selected
// (first) branch. CuPO conditionally evaluates select(), including its
// derivative, so soft-core arithmetic runs only for pairs touching a
// dummy. Flags are exact FP32 0/1 values prepared by this frontend.
"select((1-dummy1)*(1-dummy2),normalA,scA+scB);"
"normalA=select(eA,4*eA*(vA*vA-vA),0);"
"scA=select(lambdaA_vdw*eA,lambdaA_vdw*4*eA*(wA*wA-wA),0);"
"scB=select(lambdaB_vdw*eB,lambdaB_vdw*4*eB*(wB*wB-wB),0);"
"vA=(sA/r)^6;"
"wA=sA^6/(r^6+softcore_alpha*(1-lambdaA_vdw)^2*sA^6);"
"wB=sB^6/(r^6+softcore_alpha*(1-lambdaB_vdw)^2*sB^6);"
"sA=(sigmaA1+sigmaA2)/2;sB=(sigmaB1+sigmaB2)/2;"
"eA=sqrt(epsilonA1)*sqrt(epsilonA2);"
"eB=sqrt(epsilonB1)*sqrt(epsilonB2)"
```

The predicate is exactly one only when both stored flags are zero. It is zero
when either or both flags are one. No threshold, lambda normalization, distance
clamp, endpoint approximation or change to the tail correction is introduced.

The dominant first branch is ordinary endpoint-A LJ:

```text
normalA = 4 sqrt(epsilonA1 epsilonA2) [(sigmaA/r)^12-(sigmaA/r)^6]
```

The uncommon second branch remains the complete independently weighted A/B
soft-core interaction:

```text
soft = lambdaA_vdw * softcore_A + lambdaB_vdw * softcore_B
```

## How this fits the current plugin

### Particle and lambda preparation

The expression declares six FP32 input columns:

```cpp
const char* particleNames[] = {
    "q", "sigmaA", "epsilonA", "sigmaB", "epsilonB", "dummy"
};
const char* globalNames[] = {
    "lambdaA_vdw", "lambdaB_vdw", "softcore_alpha"
};
```

`prepareLJRecord()` prepares only LJ/flag columns on the host:

```cpp
return {{0.0f,
         checkedFloat(p.sigmaA), checkedFloat(p.epsilonA*scale),
         checkedFloat(p.sigmaB), checkedFloat(p.epsilonB*scale),
         p.dummy ? 1.0f : 0.0f}};
```

Column zero is then replaced by the stable GPU effective-charge array:

```cpp
update.d_column = dCharges;
update.column_stride_bytes = sizeof(float);
update.column_index = 0;
cupo_expression_prepare(expression, &update, stream);
```

The same `dCharges` address feeds expression direct space, KSpace and reciprocal
exclusion weights. This sparse-pair change does not alter electrostatics.

### Pair compilation and execution

At Context initialization, the complete unsplit Coulomb plus LJ expression is
compiled once:

```cpp
energy << float(COULOMB) << "*q1*q2/r+" << Model::ljExpression(includeLJ);
lattice.weight_expression = "q";
cupo_expression_compile(&desc, &program);
cupo_expression_instantiate(program, particles.size(), &expression, &binding);
```

`binding.pair` supplies one immutable Custom descriptor to the cell list and
DSpace. CuPO's compiler conditionally lowers the selected LJ branch; it also
performs documented particle-only preprocessing and integer-power sharing.

Per evaluation, the component executor runs:

```text
cell-list construction
    ├── direct Custom pair evaluator + exclusion cancellation
    └── reciprocal mesh using the same effective charges
join (force-only: deferred until after bonded work on compatible systems)
    └── force consumers / host energy corrections when requested
```

Graph-on mode captures the stable direct/reciprocal variants. Parameter updates,
atom reorder and storage changes continue to invalidate capture conservatively.

## H20 measurements

System: 20,303-particle MCL1 coordinates, mixed precision, Prolate, fixed
coordinates, intermediate vdW lambdas `(0.63, 0.28)`. Dummies were spread through
system order without changing the supplied MCL1 endpoint layout (endpoint-B
charge/epsilon remain zero). Therefore this is a controlled branch-cost test,
not a performance model for every two-active-endpoint alchemical system. Each
reported eager total is the
mean of two independent processes; each process used five timed blocks of 5,000
complete force evaluations. These are fixed-coordinate force timings, not MD
throughput.

| Dummy atoms | Dummy fraction | Previous eager µs | Optimized eager µs | Improvement |
|---:|---:|---:|---:|---:|
| 20 | 0.099% | 140.84 | 136.84 | 2.84% |
| 203 | 1.000% | 143.17 | 139.80 | 2.35% |
| 1,015 | 4.999% | 146.68 | 143.44 | 2.21% |

Potential energies were identical in every matched row.

A separate Nsight Systems capture for 1% dummy, graph off, measured:

| Kernel | Previous mean µs | Optimized mean µs | Change |
|---|---:|---:|---:|
| Main Custom pair | 67.38 | 57.19 | −15.1% |
| Custom exclusion cancellation | 8.70 | 8.72 | effectively unchanged |
| Custom finish | 2.04 | 2.05 | effectively unchanged |

Profiled durations are diagnostic and not benchmark rates. Total force time also
contains reciprocal, bonded and integration utility work, so its improvement is
smaller than the main pair-kernel change.

A separate matched fixed-lambda MCL1 dynamics run (all non-dummy, three repeats,
10,000 timed steps each, same H20 worker) measured:

| NVIDIA dynamics | Previous ns/day | Optimized ns/day | Change |
|---|---:|---:|---:|
| NVT, component graph off | 1070.16 | 1108.55 | +3.59% |
| NVT, component graph on | 1407.26 | 1413.00 | +0.41% |
| NPT NV Integrator/NV Barostat, graph off | 988.44 | 1008.72 | +2.05% |
| NPT NV Integrator/NV Barostat, graph on | 1239.49 | 1270.48 | +2.50% |

These are H20 matched comparisons, not an update to historical L20/native-0.3.4
numbers. The actively alchemical sparse-dummy total-force measurements above are
the more relevant evidence for the user's stated composition.

## Why the plugin does not split ordinary and dummy pairs into two forces

A tempting decomposition is “native ordinary A for all pairs plus a sparse
soft-core correction”. It is not a safe frontend-only optimization with the
current public CuPO ABI:

1. Cell-list/DSpace has no interaction-group or pair-subset traversal API for a
   Custom evaluator. A second Custom workspace would still traverse all pairs.
2. Subtracting ordinary LJ on dummy pairs can create `Inf-Inf` or fixed-point
   overflow near overlaps that the soft-core Hamiltonian was designed to avoid.
3. Excluding every dummy-touching ordinary pair and evaluating replacements as
   explicit bonded pairs is O(`N*Ndummy`), ignores neighbor-list sparsity, and the
   public bonded evaluator does not implement this soft-core expression.
4. Cross-evaluator native/Custom arithmetic is not guaranteed to cancel bitwise.

A larger future gain would require a CuPO core API for masked/interaction-group
cell-list traversal or a first-class sparse soft-core pair descriptor. Until
then, branch specialization is the safe optimization that exploits sparse
dummies without changing physics or user APIs.

## Validation

The optimized expression passed:

- host model and 2,560-case independent expression/derivative tests;
- 16 GPU configurations: two H20s × graph off/on × Ewald/Prolate × single/mixed;
- all dummy combinations in the independent CUDA oracle, particle updates,
  schedules, force groups, finite differences and verified reorder;
- MCL1 trajectory/reference and matched NVIDIA dynamics checks;
- Prolate and Ewald Compute Sanitizer memory-access checks with zero errors.

Full CUDA leak checking remains outside this claim.
