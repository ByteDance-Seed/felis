# CuPO MD with an OMM shadow Context for RMC

## Explicitly uncorrected sampling mode

`RelocationMC.setUseOMMShadowContext(true)` enables a persistent, query-only
OpenMM Context containing `PerturbNonbondedForce.OMM` (the former Legacy backend).
The parent remains CuPO. The existing RMC proposal and **OMM acceptance decision
are used without any additional CuPO acceptance test**. This is an explicitly
requested, uncorrected mixed-Hamiltonian approximation. It does not establish
invariance of the CuPO numerical Boltzmann distribution.

The default is `false`. Direct OMM RMC remains unchanged. Direct CuPO particle
queries still throw: they are not misrepresented as Prolate queries, nor routed
to PME inside the parent force.

## API

```python
perturb.setBackend(PerturbNonbondedForce.CuPO)
rmc.setUseOMMShadowContext(True)
# Configure MTM and the labile/ligand topology as before, then create Context.
```

Both backend names are accepted in code: `OMM == Legacy == 0`, `CuPO == 1`.
The `Legacy` **RMC proposal protocol** and `useLegacyAsymmetricEnergies` are
separate historical algorithm names, not nonbonded backends; they were not renamed.

Felis (Perturb/HREMD construction path, not ordinary native-CuPO vanilla):

```yaml
openmm:
  nonbonded_backend: openmm
  perturb_nonbonded_backend: cupo
  perturb_nonbonded_lrc: true
  dynamics_backend: nvidia   # openmm is also supported
  platform: CUDA
  precision: mixed
relocation_mc:
  enable: true
  use_omm_shadow_context: true
  exchange_frequency: 1000
  num_candidate_sites: 16384
```

For direct OMM instead, use `perturb_nonbonded_backend: omm` with the shadow flag
false. Felis normalizes historical `legacy` values to `omm`.

## Lifecycle and synchronization

1. During parent Context initialization, clone the System once. Retain physical
   forces, masses and constraints; select OMM on the cloned Perturb force.
2. The cloned RMC has shadow mode and automatic frequency disabled. The shadow
   uses a VerletIntegrator that is **never stepped**. Standard/NV barostats,
   Andersen thermostat and COM remover are removed from the clone; they do not
   contribute potential energy and must not independently update its state.
3. Before each manual or automatic attempt, synchronize outstanding CuPO work,
   then copy positions/velocities in original particle order, current box, every
   global parameter present in the shadow, time and step count.
4. Call the existing RMC implementation once in the shadow. It refreshes its OMM
   energy/neighbor and PME structures before particle queries. No main CuPO
   energy is evaluated for acceptance, and the shadow RNG is not reseeded between
   attempts.
5. On rejection, do not call any parent position/velocity setters. On acceptance,
   copy only moved atoms from the accepted shadow state into the saved parent
   arrays, including RMC's rotated velocities; use Context setters to notify force
   and integrator caches. No MC correction follows this commit.
6. The parent owns automatic scheduling and logging. `ExchangeResult` exposes
   `usedOMMShadowContext`. A creation warning and verbose logs explicitly record
   `acceptanceBackend=OMM cupoAcceptanceCorrection=0`. Full CuPO energies are not
   printed as if they were the OMM acceptance energies. Nonverbose per-attempt
   logs are cleared, avoiding cumulative buffering.

Host transfers are intentional for the first implementation. No raw posq copy
is performed between differently reordered CUDA Contexts; no device pointer is
shared as if it belonged to both contexts. Mixed-position roundtrips use the
public Context representation. This does not promise bitwise identity to an
entirely device-resident MTM trajectory.

## Restrictions and compatibility

- CUDA only, one device per Context, same device and precision as the parent.
  Validated CuPO mode is mixed precision, Prolate dense/full support. Keep
  whole-step CUDA graphs disabled; component graph mode was tested.
- Exactly one Perturb force and one RMC force; shadow=true requires a CuPO
  parent. Unsupported ordinary/native-CuPO/no-Perturb paths remain rejected.
- Existing RMC molecule/Hamiltonian restrictions remain enforced by the shadow.
  MTM labile atoms must be ordinary, lambda-invariant, non-dummy/non-REST2 and
  match the registered site parameters. Alchemical environment globals can vary.
- The shadow flag is construction-only. XML schema5 stores it explicitly;
  schemas2–4 always restore false. Rebuild RMC core, CUDA plugin and bindings
  together. Perturb XML backend values remain unchanged.
- Mutable RMC scalars (including temperature) synchronize on
  `rmc.updateParametersInContext()`. Candidate count/topology/protocol changes
  still require parent reinitialization. Explicit seed changes reset the shadow
  RNG as in the ordinary implementation; ordinary attempts do not reset it.
- Global Context parameter/lambda changes are synchronized every attempt.
  **Non-global physical-force changes require parent reinitialization**, rebuilding
  both contexts. Perturb `updateParametersInContext()` increments a generation
  counter: the next shadow attempt throws rather than use stale parameters.
  Changes to other physical forces must also follow this reinitialization rule.
- A platform failure during the two parent setters is surfaced as an exception,
  not hidden as an MC rejection. Callers must stop/recover the simulation rather
  than continue after a potentially partial commit.
- Shadow RNG state is not added to the parent OpenMM checkpoint format. Exact
  stochastic continuation across checkpoint reload/reinitialization is not
  claimed. Each HREMD replica owns its own shadow and RNG; no new HREMD coordinator
  protocol or shadow-pool sharing is introduced.
- Additional Context/PME memory and boundary synchronization costs must be
  measured for high-replica production use. No RMC performance improvement or
  long-time ensemble correctness is claimed by these short correctness tests.

## Verification

- `TestSerializeRelocationMC`: schema5 roundtrip, old-schema false default,
  missing new field rejection.
- Perturb backend C++/Python tests: `OMM` canonical enum and `Legacy` alias,
  historical XML and existing backend-switch contracts.
- `RELOCATIONMC_SHADOW_ONLY=1 TestCudaRelocationMC mixed`: an independent OMM
  decision oracle across repeated attempts, persistent RNG, accepted/rejected
  commits, changed box/lambda/temperature, automatic MD and parameter guards.
- `python/tests/test_shadow_context_cuda.py` (set `RMC_TEST_CUDA=1`): real rigid
  three-site water geometry, COM momentum/kinetic energy, unchanged non-moved
  atoms, automatic RMC, and next-step cache invalidation against a freshly
  constructed CuPO Context. Set `RMC_TEST_NV=1` for compatible NV dynamics.

**Use a single OpenMM ABI throughout.** In particular, an old OpenMM8.4 NV
binary/wrapper must not be combined with freshly built OpenMM8.6 Perturb/RMC.
Rebuild NV dynamics and its bindings against the same OpenMM headers/library.

## Per-attempt wall timing

Every returned `ExchangeResult`, including rejected and no-eligible attempts,
exposes the following default-zero `double` fields in **seconds**. They use
`std::chrono::steady_clock` host wall time, not CUDA event/kernel execution time.
Timings are collected even when verbose logging is off. Exceptions do not return
an `ExchangeResult` and do not produce a completed timing record.

| Field | Measured interval |
|---|---|
| `totalWallSeconds` | Outermost `performExchange` entry through completion, before writing the logfile. Includes the required existing synchronization, transfers, OMM work, parent commit, and orchestration overhead. |
| `parentSyncSeconds` | The existing pre-transfer `cuCtxSynchronize()` wait in the CuPO parent. May include unfinished MD work; not solely RMC GPU work. |
| `stateDownloadSeconds` | Parent positions, velocities and current box read into host arrays. |
| `stateUploadSeconds` | Copy host state into the shadow, including box, positions, velocities, time, step and global parameters. Includes associated host bookkeeping. |
| `energyPreparationSeconds` | Existing inner OMM full-energy call preparing direct/neighbor/PME data before proposal queries. |
| `kernelWallSeconds` | Inner OMM RMC kernel-method envelope: candidate work, acceptance decision and, on acceptance, commit to the shadow. Includes its existing transfers/waits. |
| `shadowInnerWallSeconds` | Inner OMM `performExchange` total before its (disabled) logging. Contains `energyPreparationSeconds` and `kernelWallSeconds`; preserved before the outer total replaces `totalWallSeconds`. |
| `parentCommitSeconds` | Accepted shadow state download, moved-atom validation, host-array patching and parent position/velocity setters. Exactly zero on rejection. |

**Inclusive/nested, not an additive list:** `totalWallSeconds` contains all
stages and `shadowInnerWallSeconds` contains inner preparation/kernel work. Do
not sum all eight fields. The six exclusive intervals
`parentSyncSeconds + stateDownloadSeconds + stateUploadSeconds +
energyPreparationSeconds + kernelWallSeconds + parentCommitSeconds` are a
breakdown bounded by the total, with unclassified orchestration overhead.
For direct OMM RMC, only total/preparation/kernel are populated; all
shadow-specific fields stay zero. Existing accepted-verbose direct OMM
post-energy diagnostics remain part of the total's unclassified overhead.

Instrumentation adds **no energy/force queries and no GPU synchronization**.
Existing API calls can include implicit synchronization. Consequently a stage
may absorb preceding queued GPU work, and completion of asynchronously enqueued
work after the method returns is not forced into that stage or the total. These
are observable host-call costs, not a complete disjoint accounting of GPU time.
Construction/JIT setup outside an attempt and logfile formatting/write/flush
are excluded from `totalWallSeconds`. Use independent end-to-end MD wall timing
for total production overhead, especially with frequent verbose log flushing.

With existing verbose logging enabled, each outer invocation writes exactly one
line beginning with `timingSeconds`, followed by all eight `field=value` pairs,
`contextStep`, `contextTimePs`, and `contextReplicaId` (the parent's current
`replica_id` global, or `-1` when absent). The line ends with
`timingSemantics=inclusive-nested logfileWriteExcluded=1`. Attribute HREMD
records using `contextReplicaId`, not process rank: lambda state can change.
The shadow clone remains nonverbose and writes no separate attempt log. Use a
unique per-process/per-rank logfile chosen after forking and before Context
creation; timing does not introduce a new configuration or XML field.

Rebuild the RMC core library, CUDA plugin, tests and Python bindings together:
adding result fields changes the C++ `ExchangeResult` ABI. Force XML and the
shadow selection API are unchanged. `TestRelocationMC` checks CPU timing
chronology, default zeros, exclusive-stage bounds, inner-field preservation,
nonverbose behavior and per-attempt log attribution. The binding test
`python/tests/test_exchange_timing.py` requires rebuilt bindings but no GPU.
