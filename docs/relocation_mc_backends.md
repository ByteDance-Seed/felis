# RelocationMC: OMM Perturb and explicit CuPO shadow approximation

When `relocation_mc.enable: true`, Felis requires an **actual Perturb force**
through the Perturb/HREMD entry. A configuration label alone does not create it.
The Perturb backend name is `omm` (the default) or `cupo`, matching the unified
plugin's `PerturbNonbondedForce.OMM` / `PerturbNonbondedForce.CuPO` backend
selectors. This does not change the RMC Legacy protocol
or asymmetric-energy algorithm names, nor `openmm.nonbonded_backend`.

| Effective nonbonded path | RMC enabled |
|---|---|
| Ordinary vanilla OpenMM | Error, even with the shadow flag |
| Old non-Perturb OpenMM alchemical path | Error, even with the shadow flag |
| Native CuPO vanilla MD | Error, even with the shadow flag |
| CuPO-Perturb without shadow opt-in | Error |
| CuPO-Perturb with shadow opt-in and supporting RMC plugin | Uncorrected approximation described below |
| Perturb OMM through Perturb/HREMD, without shadow flag | Supported; existing ligand/water/plugin checks apply |
| Perturb OMM with shadow flag | Error: shadow mode requires CuPO |

## Ordinary OMM Perturb configuration

Use the Perturb/HREMD entry, with valid ligand, water and lambda configuration:

```yaml
openmm:
  nonbonded_backend: openmm
  perturb_nonbonded_backend: omm

relocation_mc:
  enable: true
  use_omm_shadow_context: false  # default
```

`nonbonded_backend: openmm` leaves the ordinary native-CuPO selector off;
the Perturb protocol replaces the stock nonbonded force with OMM Perturb.
This does not enable RMC for the ordinary vanilla entry. The OMM path with the
shadow flag off remains unchanged and supports older RMC plugins without the
shadow API.

## Explicit CuPO + OMM shadow approximation

```yaml
openmm:
  platform: CUDA
  precision: mixed
  nonbonded_backend: openmm
  perturb_nonbonded_backend: cupo

relocation_mc:
  enable: true
  use_omm_shadow_context: true
```

**This is an uncorrected mixed-Hamiltonian approximation, not exact CuPO RMC.**
MD uses the CuPO parent Context, while RMC uses a persistent OMM shadow Context
and **ONLY OMM acceptance**. There is **no extra CuPO acceptance check** and no
CuPO correction of the OMM decision. Equilibrium consistency with the CuPO
Hamiltonian is **not guaranteed**. Felis emits a warning when building this
configuration. Do not treat its samples as demonstrated CuPO-equilibrium samples.

The flag defaults to `false` and requires a real YAML/JSON boolean, not a string
or integer. Shadow mode requires both the configured and actual Perturb backend
to be CuPO, and a RelocationMCPlugin exposing `setUseOMMShadowContext(bool)` and
`getUseOMMShadowContext()`. An older plugin is rejected, not silently used without
the flag. Configure this before creating the Context; only one RMC force is
supported in shadow mode. The plugin handles persistent-shadow synchronization;
Felis explicitly sets the flag on the actual RelocationMC force.

Context global parameters (including lambda/replica-state parameters) are
synchronized before each shadow attempt. Non-global physical parameter edits
require reinitializing the parent Context, which rebuilds the shadow as well;
both Contexts must be rebuilt consistently. Updating Perturb particle/exception
parameters in place is detected and the next shadow attempt raises an error
rather than using stale shadow parameters.

## Early errors and disabled RMC

Backend checks run before topology/coordinate reading and Context creation.
HREMD checks all state configurations before building its shared System. Before
adding RMC, Felis also checks the actual Perturb backend (including older
CuPO-only wheels), then verifies the shadow API before loading coordinates.
A stale or misleading configuration cannot bypass these restrictions.

To retain an unsupported nonbonded path, disable RMC explicitly:

```yaml
relocation_mc:
  enable: false
  use_omm_shadow_context: false
```

The rule is independent of `dynamics_backend`: selecting an NVIDIA integrator
does not itself select a CuPO nonbonded force. RMC-off requests retain existing
backend behavior; no fallback or implicit backend switch is introduced.
