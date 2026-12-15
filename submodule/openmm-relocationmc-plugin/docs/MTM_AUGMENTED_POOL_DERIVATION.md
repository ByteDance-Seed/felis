# RelocationMC paired whole-box pool: augmented-state proof

## Scope

This note proves the paired common-pool construction used by the MTM protocol. It is not the standard presentation that independently regenerates `K-1` reverse trials. The proof instead treats the complete ordered pool and its selected slot as auxiliary variables and pairs every forward event with a reverse event by an involution.

The proof requires all of the following.

1. Before selection, the `K` complete rigid poses are independent draws from one state-independent density `h0` over the whole periodic box and orientation space.
2. The selected old molecule and every generated pose have the same rigid internal conformation. In production this means applying Haar rotations to the actual selected molecule's PBC-safe relative coordinates, not to a static absolute orientation table.
3. `h0` is positive on the exact old pose. The old pose is inserted into the selected reverse slot without changing its image convention.
4. All nonselected pool entries are retained exactly. They are not resampled after observing which candidate was selected.
5. Source selection and the proposed-state reverse source partition are evaluated exactly.

For whole-box uniform anchors and Haar-uniform rotations, `h0` is constant. The general derivation below retains `h0` to show precisely why no separate region-volume factor remains.

## Forward augmented event

Let `x` be the current molecular state. A forward action `a` chooses a source region `S`, target region `T`, and source molecule `D`. Its probability is

```
h_x(a) = g_f * exp(beta*s_D)/Z_S(x),
Z_S(x) = sum_{m in S(x)} exp(beta*s_m(x)).
```

Draw an ordered auxiliary pool

```
Z = (z_1, ..., z_K),     z_i iid from h0.
```

Only entries whose anchors lie in `T` are forward candidates. For a valid pose `z`, define

```
w(z) = exp(-beta*u(z))/h0(z).
```

A nonfinite candidate has zero weight. Define

```
W_f = sum_{i: z_i in T} w(z_i).
```

If `W_f=0`, reject. Otherwise choose the labelled slot `J` with probability

```
P_f(J | Z,x,a) = w(C)/W_f,     C=z_J.
```

The proposed state `y` replaces `D` by `C`. Slot labels are part of the auxiliary state, so duplicate poses do not make the map ambiguous.

Ignoring the final accept/reject draw, the density of this complete forward event is

```
rho_f = pi(x) * h_x(a) * product_i h0(z_i) * w(C)/W_f.
```

## Paired reverse event and involution

Construct the reverse pool by replacing only the selected slot with the exact old pose:

```
z'_J = D,
z'_i = z_i  for i != J.
```

From `y`, the reverse action `a*` selects the inserted molecule `C` in region `T` and proposes toward `S`. Reverse candidates are pool entries in `S`; the old pose is therefore always present. Define

```
W_r = w(D) + sum_{i != J: z_i in S} w(z_i).
```

The reverse event selects the same labelled slot `J`, now containing `D`, with probability `w(D)/W_r`. Its density is

```
rho_r = pi(y) * h_y(a*)
        * h0(D) * product_{i != J} h0(z_i)
        * w(D)/W_r.
```

Applying the same operation again replaces `D` by `C` in slot `J` and recovers `(x,Z,J)`. Thus this is a one-to-one, measure-preserving involution on the augmented event space.

## Density ratio

The target-density ratio is

```
pi(y)/pi(x) = exp(-beta*DeltaU).
```

The exact reverse/forward action ratio is

```
h_y(a*)/h_x(a)
  = (g_r/g_f) * (Z_S(x)/Z_T(y)) * exp(beta*(s_C-s_D)).
```

The pool-density ratio is

```
[h0(D) product_{i!=J}h0(z_i)] / product_i h0(z_i)
  = h0(D)/h0(C).
```

The categorical-selection ratio is

```
[w(D)/W_r] / [w(C)/W_f]
  = [exp(-beta*u_D)/h0(D)]/[exp(-beta*u_C)/h0(C)] * W_f/W_r.
```

Multiplying these terms cancels both `h0` factors. The logarithm of the resulting Metropolis ratio is

```
log r = log(g_r/g_f)
      + log Z_S(x) - log Z_T(y)
      + beta*(s_C-s_D)
      + log W_f - log W_r
      - beta*(DeltaU-(u_C-u_D)).
```

This is the general acceptance formula. If the supported energy model proves `DeltaU=u_C-u_D`, the final residual is zero, but the equality must be validated against an independent energy oracle rather than silently assumed.

The final acceptance is `min(1,r)`, evaluated as `logr>=0 ? 1 : exp(logr)`. Because the reverse event has ratio `1/r`, every paired augmented event satisfies

```
rho_f * min(1,r) = rho_r * min(1,1/r).
```

Summing over pools and selected slots preserves detailed balance in the physical states.

## Reciprocal-energy coefficients and the residual

The source-selection score and physical energy difference use different coefficients.  Let the linear reciprocal operator be `G`, and write the old and proposed charge distributions as `B+D` and `B+C`.  Then

```
s_D = u_D + <D,GD>,
s_C = u_C + <C,GC>,
Delta U_recip = u_C-u_D + 0.5*(<C,GC>-<D,GD>).
```

Here `<pose,G pose>` is the **isolated-molecule reciprocal mesh contribution** returned as `sqrt(k_e)*sum(q*psi_pose)`.  It is not the analytic Ewald self correction.  The source score contains one complete copy because it uses `q*psi_full`; the quadratic physical energy contains one half.  Each `q*psi` product multiplies `SQRT_ONE_4PI_EPS0` exactly once.

The analytic Ewald self correction is proportional to `sum(q_i^2)`, the net-charge correction depends on the unchanged molecular/system net charge, and the zero-exception reciprocal correction depends on rigid internal distances.  They therefore cancel separately for the identical rigid charge set.  They must not be folded into the isolated-molecule mesh term or counted twice.

Controlled component and full-Context oracles over multiple translations and orientations establish

```
U(y)-U(x) = u_C-u_D+isolatedReciprocalDelta,
isolatedReciprocalDelta = 0.5*(<C,GC>-<D,GD>).
```

The same comparison was repeated in single, mixed, and double precision with the PME stream enabled and disabled.  Adding the measured term reduced the Context-energy discrepancy from roughly `3e-4`–`2e-3` kJ/mol to `1e-7`–`5e-5` kJ/mol.  The supported implementation therefore sets `energyResidual=isolatedReciprocalDelta` and includes `-beta*energyResidual` exactly once in the final log ratio.  Component-level checks are required; agreement of total energies alone could hide a factor-of-two error.

## Why there is no explicit volume ratio

With whole-box uniform anchors and Haar-uniform orientations, `h0` is the same constant for every supported pose. The region measure affects how many generated entries fall into each region and therefore affects `W_f`, `W_r`, and the probability of an empty eligible set. It must not also appear as an explicit `V_T/V_S` multiplier.

For a hypothetical nonuniform state-independent proposal, the valid weight is `exp(-beta*u)/h0`. Omitting `1/h0` generally violates detailed balance. `TestMTMAugmentedPool` includes such a negative control.

## Nonselected points are conditionally biased

The nonselected entries are iid `h0` only before categorical selection. For example, with `K=2`, after conditioning on slot 0 being selected as a particular target pose `C`, the posterior of slot 1 is proportional to

```
h0(z_1) * w(C)/(w(C) + 1[z_1 in T] w(z_1)).
```

This is generally not `h0(z_1)`. The proof does not assume otherwise. It conditions on the complete realized pool, retains every nonselected point, and includes `w(C)/W_f` and `w(D)/W_r` explicitly in the two event densities. Resampling nonselected points after selection, or replacing their conditional density by iid `h0`, would invalidate the involution.

## `K=1` reduction

For one trial, a target pose `C` gives

```
W_f = w(C),    W_r = w(D).
```

In the one-particle independence-proposal control, the acceptance becomes

```
min(1, w(C)/w(D))
= min(1, pi(C)h0(D)/(pi(D)h0(C))),
```

which is ordinary Metropolis-Hastings. Whole-box draws that remain in the source region give a self transition.

## Numerical-coordinate closure

The involution preserves the complete state representation.  In mixed precision this means retaining both the OpenMM float4 base and float4 correction for the actual old pose, every Haar-generated pose, the selected candidate, and the accepted commit.  Energy evaluation is a separate contract: every term in one acceptance decision must use the coordinates and formulas of the active OpenMM numerical Hamiltonian.  Since the current mixed main PME grid and direct force use the float4 base, MTM uses that same base for full-grid queries, deleted/candidate scratch grids, and direct pair corrections.  It never subtracts a corrected-coordinate scratch grid from a base-coordinate full grid.  Double precision uses double4 for both state and energy.  Thus reverse support is exact in the represented state while the acceptance ratio remains closed under the Context's actual energy operator.

## Empty and invalid cases

- No target candidate, or all target candidate weights zero: `W_f=0`, reject without state mutation.
- The reverse pool always contains exact `D`. If its energy, proposal density, or weight is invalid, the whole proposal is invalid and must reject.
- A source partition or exact proposed-state reverse partition containing a nonfinite term invalidates the whole proposal.
- A nonfinite individual generated candidate has zero weight and cannot be selected.
- Source/target molecule counts used in `g_f` and `g_r` are the current and proposed counts respectively.

## Finite discrete oracle

`tests/TestMTMAugmentedPool.cpp` exhaustively enumerates every ordered pool and selected slot. It checks:

1. event-by-event equality under the pool-slot involution;
2. normalization, detailed balance, and target stationarity after marginalizing the pool;
3. `K=1` reduction to ordinary independence Metropolis-Hastings;
4. a two-state target `(1/3,2/3)` with `K=2`, whose transition matrix is
   `[[1/4,3/4],[3/8,5/8]]` and whose stationary distribution is exactly `(1/3,2/3)`;
5. a four-state, nonuniform-`h0` model, including a negative control that omits `1/h0`;
6. an explicit posterior calculation showing conditional bias in a retained nonselected point.

The oracle is independent of OpenMM and CUDA. Molecular tests must additionally verify Haar moments, exact preservation of the selected source conformation, reverse support, exact proposed-state `Z_T(y)`, and agreement of `DeltaU` with `u_C-u_D` under every supported force configuration.
