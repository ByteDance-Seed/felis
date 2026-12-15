# CuPO PerturbNonbonded HREMD (opt-in)

For ordinary MD with the **native NV CuPO NonbondedForce**, see
[Native CuPO vanilla MD](cupo_native_vanilla.md). That is a separate vanilla-only
backend, not native alchemical/HREMD support.

The low-level `GlobalKeys` default Perturb backend is `omm`, while top-level
ABFE v2 defaults (`ABFEInputConfig` / `recipes/default_abfe.toml`) use
`perturb_nonbonded_backend: cupo`. Both `submodule/perturb-nonbonded-force` and
`submodule/openmm-relocationmc-plugin` strictly require CUDA Toolkit `>= 13.4`
and a matching CuPO runtime (`--cupo-runtime-dir <path>`) at build and load
time, and compile both `OMM` and `CuPO` backends into the plugin **before**
creating a CUDA Context.

## RelocationMC and Hamiltonian settings

CuPO + RelocationMC is available only via explicit
`relocation_mc.use_omm_shadow_context: true` and a supporting
`RelocationMCPlugin` build. This is an **uncorrected mixed-Hamiltonian
approximation**: RMC uses ONLY OMM acceptance, with **no extra CuPO acceptance
check**; equilibrium consistency with CuPO is **not guaranteed**. See
[RMC backends](relocation_mc_backends.md) for configuration, warnings and plugin
requirements.

The CuPO system builder uses periodic exclusions, physical 1-4 replacement
forces, softcore alpha 1.0 and **enabled** analytic endpoint LJ long-range
correction, matching the Perturb-force default for both backends. Configure
`openmm.perturb_nonbonded_lrc: true` explicitly for production. Setting it to
`false` is an explicit Hamiltonian change and emits a warning. This flag belongs
to the Perturb force and is not inherited from the discarded ordinary GROMACS
NonbondedForce (whose tail setting remains unchanged).

**Migration:** earlier CuPO integration builds inherited the GROMACS force's
`false` flag; the default is `true`. Do not resume an old LRC-off
run/checkpoint under LRC-on or mix its energy/free-energy records. Explicitly
set `false` only when intentionally reproducing historical LRC-off runs. This is
LJ tail correction, not a switch for long-range electrostatics, which remains
enabled.

The CuPO plugin evaluates its analytic dispersion correction as
`(lambdaA_vdw*C_A + lambdaB_vdw*C_B)/(lambdaA_vdw+lambdaB_vdw)/V` inside the
nonbonded energy path. It adds no CustomVolumeForce or extra pair traversal.
Endpoint coefficients are cached for unchanged particle parameters, cutoff and
REST2 scale; new LJ windows need only the scalar mixture. NPT uses the current
box volume, and particle updates invalidate the endpoint cache.

The `PME` public enum on Perturb force does **not** mean CuPO's Prolate
reciprocal solver uses OpenMM's original PME kernel. Explicitly set
`PERTURB_CUPO_SPLITTING=prolate`, `PERTURB_CUPO_CUDA_GRAPH=1` and document any
changes to these performance options. FELIS's HREMD resume fingerprint does not
encode CuPO environment options, so keep those environment variables consistent
across restarts.

**NPT box-size limitation:** the CuPO cell-list requires at least three cutoffs
of box length in each orthorhombic direction. Small solvent boxes (~3 nm edge at
a 1 nm cutoff) can fail under NPT volume fluctuations with
`cupo_cell_list_update_box: cell-list box is too small`. For this reason,
top-level ABFE v2 workflows keep solvent-leg (`sysA`) HREMD on the `omm`
Perturb backend while allowing `cupo` on `sysB` and Boresch NPT stages. Do not
quietly reduce the cutoff or substitute NVT for NPT.

## NVIDIA dynamics (separate opt-in)

Select `openmm.dynamics_backend: nvidia` to explicitly build
`nv_openmm_plugin.LangevinMiddleIntegrator` and
`nv_openmm_plugin.MonteCarloBarostat`; it never silently falls back to stock
OpenMM. The NVIDIA package must be installed with matching OpenMM/CUDA/CuPO
libraries. Only CUDA/mixed and LangevinMiddle dynamics are supported here.
The NVIDIA integrator removes COM itself with `comFrequency=1`, matching
FELIS's every-step stock CMMotionRemover; the stock remover is omitted so COM
is not removed twice. Temperature, friction, timestep, constraint tolerance,
barostat pressure (in bar), move frequency and seed policy are preserved.

Set `PERTURB_CUPO_CUDA_GRAPH=1` before creating a Context and inspect capture
and replay counters with `PERTURB_CUPO_GRAPH_TRACE=1` when needed.
The CuPO component graph is distinct from NVIDIA's whole-step MD graph: the
latter is not supported for Perturb/Boresch force types and must not wrap the
CuPO component capture. Set `CUPO_PLUGIN_WHOLE_STEP_GRAPH=0` when combining
NVIDIA dynamics with Perturb/Boresch forces.
