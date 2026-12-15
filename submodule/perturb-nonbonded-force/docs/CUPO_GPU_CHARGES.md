# GPU effective-charge preparation — working change

## Status

**Implemented, committed and verified on dual NVIDIA H20 GPUs.**
This change is based on `04bad17`; after the subsequent physics-equivalent
sparse-dummy branch optimization, the current fully retested binary SHA256 is
`4d8ed065c33ae1978a0d2bc77b27049ad0be0bea8039bedaf7142043005e5dd6`.

| Check | Status / evidence |
|---|---|
| Matched OpenMM 8.4 CUDA library and expanded test executable build | PASS |
| Serialization, host model, independent expression/derivative tests | 3/3 PASS |
| Exact embedded CUDA source, offline NVRTC compilation for SM89 and SM90 | 2/2 PASS |
| GPU numerical/graph/reorder/correction matrix | 16/16 PASS: 2 GPUs × eager/graph × Ewald/Prolate × single/mixed; all nine active graph keys observed |
| CUDA memory-access checks | Prolate and Ewald full mixed suites PASS, `ERROR SUMMARY: 0 errors`; leak checking disabled, so no new clean leak claim |
| MCL1 NVIDIA dynamics | 36/36 runs PASS, with 44 stock-PME reference comparisons |
| MCL1 trajectory simulation | PASS: 10,000 production steps and 8 reference comparisons |
| Matched charge-update benchmark | 36.9× eager and 38.0× graph-on lower wall time than `04bad17` for mutation + full force evaluation; see scope caveat below |

External GPU verification logs and MCL1 benchmark artifacts were archived
outside this plugin repository during H20 validation. The original
graph report remains historical evidence for `04bad17`; this change has its own
fresh results.

## Data flow

```text
HOST                                         GPU
Context globals / replica schedule
    │  four FP64 scalar kernel arguments ──► interpolate qA/qB/qC + sqrt(REST2)
    │                                           │
Static endpoint charges + flags ────────────► persistent endpoint buffer
(initialization, edits, OpenMM reorder)           │
                                                 ▼
                                    stable CudaArray<float> q_eff
                                      ├─ expression d_column, column 0
                                      ├─ KSpace d_charges
                                      ├─ DSpace exclusion d_weights
                                      └─ FP64 reduce stored FP32 q and q²
                                                 │
self/background corrections ◄───── two scalars, only when fresh reciprocal
(current volume)                    energy corrections are needed
```

`qC=0` for dummy atoms; otherwise `qC=(qA+qB)/2`. No normalization of the three
charge lambdas is introduced. Interpolation uses explicitly rounded FP64
operations and then stores FP32, retaining the previous preparation law. The
reduction uses those **stored** FP32 charges, not higher-precision intermediates.
Reduction order can change the last FP64 bits of the correction constants.

The production frontend no longer builds or uploads a host effective-charge
array. CuPO's `d_column` API can perform internal device-side copying/packing;
**avoiding host-to-device charge transfer is not identical to eliminating all
copies**. The first full input record supplies a finite zero placeholder for q;
the device column replaces it after each full host record update.

## Work and transfers by event

| Event | Host work / transfers | GPU work |
|---|---|---|
| Initial setup | Upload double endpoint/flag records, non-charge LJ schema and exclusions | Allocate stable q array; compile preparation module once; calculate q and sums; prepare CuPO column |
| Charge lambda only | Resolve scalars; no particle-array upload; reuse ready LJ tail | Calculate q and sums; update device column |
| vdW lambda only | CuPO global update; optional legacy-tail calculation | CuPO dependency preparation; retain q |
| REST2 change | Prepare/upload scaled LJ records; optional legacy-tail update | Recalculate q/sums and reapply device column after host records |
| Particle edit / OpenMM reorder | Remap/upload endpoint records, LJ records and exclusions | Recalculate q/sums in current input order |
| Unchanged force-only MD step | No new preparation synchronization | No charge-preparation kernels |
| Reciprocal energy after q changed | Download 16 bytes of charge sums alongside energy readback | Previously calculated sums reused |
| Energy at changed volume but unchanged q | Reuse sums; evaluate background at current volume | Usual box refresh and force/energy evaluation |

Each changed charge state also returns a **four-byte validation flag**. Overflow
or nonfinite derived charges are replaced with finite placeholders and rejected
before force evaluation. The next attempt must fully prepare inputs; correcting
an invalid lambda can therefore restore a valid state without stale data. Actual
CUDA/graph failures retain the existing fail-closed behavior.

The LJ tail remains the historical endpoint-weighted convention. It is not
replaced by an integral of the soft-core expression. Its first requested value
may require a host particle traversal, even if the latest change was charge-only.
The endpoint/flag upload uses four doubles per atom to retain original endpoint
precision; reorder/update overhead must be measured, not assumed to improve.

## Lifetime and graph rules

- `CupoChargePreparer` owns all charge/preparation CUDA arrays and its compiled module.
- KSpace and the exclusion descriptor borrow the same stable q-array address.
- Preparation runs on OpenMM's current stream, outside component capture.
- Prior graph readers are drained before updates; existing conservative parameter/order invalidation is retained.
- Graphs and CuPO consumers are destroyed before the charge array/module. The owning CUDA context is selected during teardown.
- No new user API, new CuPO ABI, change to the custom pair expression, or reciprocal approximation is introduced.

## Added tests (GPU-executed and passing)

The existing CUDA suite now also checks:

1. A 777-particle, non-power-of-two multi-block reduction; exact FP32 charge
   comparison against an independently written host formula, heterogeneous
   dummy/REST2 flags, zero/negative/non-normalized weights and zero REST2.
2. Changed input permutation and endpoint/flag edits, with stable device address.
3. GPU sums versus sums of the stored FP32 values; derived-charge overflow
   rejection, finite placeholder values and public-Context recovery.
4. Isolated changes to each lambda, including vdW-only updates after a device
   column update, force-only preparation followed by energy, and unchanged tail
   corrections on charge-only changes.

Existing tests additionally cover independent PME/LJ oracles, finite differences,
force groups, schedules, particle updates, boxes, lazy tails, graph on/off parity,
true energy-only graph keys and a verified OpenMM reorder.

Run the existing matrix on an authorized two-device worker with a **fresh output**:

```bash
# Run the built CuPO CUDA test suite across precisions/splittings/graph modes:
for splitting in ewald prolate; do
    for graph in 0 1; do
        for precision in single mixed; do
            PERTURB_CUPO_SPLITTING="$splitting" PERTURB_CUPO_CUDA_GRAPH="$graph" \
                ./build/platforms/cuda/tests/TestCudaCupoPerturbNonbondedForce "$precision"
        done
    done
done
```

The saved run checked all 16 configurations and trace records, two full
memory-access suites, MCL1 trajectory/reference validation and matched graph-on/off
dynamics. Nsight traces of 200 changing-charge evaluations show:

- old path: 600 H2D copies totaling 163,381,600 bytes;
- new path: no H2D copies in the capture range; 200 D2H copies totaling 800 bytes
  for the finite/range validation flag;
- new preparation means: 4.64 µs charge interpolation/reduction input kernel,
  1.78 µs reduction, and 1.09 µs CuPO device-column update (profiled timings,
  not benchmark rates).

For 20,303-particle MCL1 coordinates, alternating `lambdaA_charge` between 0.94
and 0.98 while evaluating full forces took 172.82 µs/update versus 6369.59 µs
for `04bad17` in eager mode (36.9×), and 159.89 versus 6080.20 µs with graphs
(38.0×). This benchmark isolates **charge mutation plus complete force
evaluation at fixed coordinates**; it is not MD throughput or pair-only timing.
Old/new sampled forces were bit-identical; maximum absolute energy difference
was 3.1e-7 kJ/mol.

In fixed-lambda NVIDIA dynamics, matched old/new H20 changes were small and
mixed-sign: +0.8%/+1.7% NVT throughput for eager/graph, and +0.04%/-0.68% NPT.
These variations do not establish a general steady-state speedup, as expected:
unchanged steps already avoided the old host charge preparation path.

## Source map

- `platforms/cuda/include/CupoChargePreparer.h`, `src/CupoChargePreparer.cpp`: GPU preparation and reduction.
- `platforms/cuda/src/CudaCupoPerturbNonbondedKernels.cpp`: change detection, stream ordering, bindings and lazy correction readback.
- `platforms/cuda/include/CupoPerturbModel.h`: non-charge host record preparation; old full preparation retained only as a host oracle.
- CuPO `include/cupo/expression.h:140–173`: device-column contract, full-host-update ordering and lifetime requirements.

For the separate custom-pair performance assessment, see
[CUSTOM_PAIR_OPTIMIZATION.md](CUSTOM_PAIR_OPTIMIZATION.md).
