# TSS checkpoint and resume configuration

TSS uses the same `openmm.checkpoint_interval` unit as HREMD: **MD steps**.
One TSS update advances each replica by
`integrator.nstep_per_snapshot` MD steps. The protocol derives the periodic
checkpoint cadence by dividing those two settings; callers must not convert
the checkpoint setting to an update count themselves.

## Direct TSS invocation

[`checkpoint.yaml`](checkpoint.yaml) is a timing/resume overlay, not a complete
simulation input. Prepare a valid system config (including topology,
coordinates, output directory/stem and alchemical settings) and a matching
TSS config (including windows and replica/worker counts) first. Then add the
overlay after those configs so its settings take precedence:

```bash
python -m felis.app.dyn.tss \
  --cfg /path/to/system.yaml /path/to/tss.yaml \
        /path/to/felis/examples/tss/checkpoint.yaml
```

The equivalent timing settings can be passed directly with `--tkv`:

```bash
python -m felis.app.dyn.tss \
  --cfg /path/to/system.yaml /path/to/tss.yaml \
  --tkv i:openmm.checkpoint_interval:125000 \
        i:integrator.nstep_per_snapshot:2500 \
        i:integrator.nsnapshots:200 \
        i:openmm.resume:1
```

This schedules a periodic checkpoint every `125000 / 2500 = 50` updates.
The configured DCD interval is `125000` MD steps, not `125000` updates and not
`125000 * 2500` steps. Both interval settings must be positive integers, and
the checkpoint interval must be exactly divisible by the update step count.
For example, `125001` checkpoint steps with `2500` steps per update is invalid;
TSS reports an error rather than rounding it. A final checkpoint may also be
written at the end of the requested run.

## ABFE launch

The ABFE stage passes `md_checkpoint_interval` through unchanged as MD steps.
`md_traj_interval` becomes `integrator.nstep_per_snapshot`; the conversion to
an update cadence happens only inside TSS. For example, the following fields
can be used in a copy of [`../abfe/abfecfg.yaml`](../abfe/abfecfg.yaml):

```yaml
tss_enable: 1
rmc_enable: false
rmc_use_omm_shadow_context: false
md_checkpoint_interval: 125000
md_traj_interval: 2500
md_sol_nsnapshots: 500
md_pro_nsnapshots: 500
```

At the ABFE example's `md_integrator_dt_ps: 0.004`, `500` updates of `2500`
steps retain its `5 ns` production length per replica. Do not replace
`md_checkpoint_interval: 125000` with `50`. TSS with RelocationMC is rejected
explicitly; the HREMD RelocationMC path is unchanged.

## Resume behavior

The direct simulation config's `openmm.resume` defaults to `true`.

| Setting | Existing output for the directory/stem | Behavior |
| --- | --- | --- |
| `resume: true` | None | Start a new run. |
| `resume: true` | A compatible saved checkpoint and required replica files | Resume after validating run metadata and checkpoint consistency. |
| `resume: true` | Incompatible or incomplete saved output | Report an error; do not silently start a different run. |
| `resume: false` | None | Start a new run. |
| `resume: false` | Existing database, replica checkpoint or trajectory | Report an error; do not resume, delete or overwrite the existing run. |

For an explicitly fresh direct run, select an unused directory/stem and add
`i:openmm.resume:0` to `--tkv`. Setting `resume: false` is **not** a request to
erase previous output. Keep the original database and replica files if you
intend to resume that run later. Compatible extensions of the requested run
length are still supported with `resume: true`; other compatibility checks
remain in force.

## Legacy checkpoints

New checkpoints record compatibility metadata version **2**, with the common
checkpoint interval expressed in MD steps. Version-1 metadata recorded the
older TSS update-count interpretation. The current version rejects these
legacy records instead of guessing or silently rescaling their fields.
Do not edit the metadata version to force acceptance. Keep legacy artifacts
with the software version that produced them, or start a new run in a fresh
output location. Records without compatibility metadata are likewise not
automatically upgraded.
