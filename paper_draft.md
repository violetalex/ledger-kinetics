# A depth-truncated kinetic method for long-range interacting systems

**Target journal**: Molecular Simulation (Taylor & Francis) — methods section.

---

## Abstract

*(draft, ~200 words)*

Kinetic simulation methods typically assume either *molecular chaos* (the
direct simulation Monte Carlo method) or *no collisions* (the Vlasov/mean-field
approximation). Neither is well suited to systems with long-range interactions,
where collective behaviour and discrete granularity are both important. Here we
present a **depth-truncated kinetic hierarchy** in which the zeroth order is set
by the *potential range* — binary collisions for hard/short-range potentials,
the Vlasov mean field for soft/long-range potentials — and each successive depth
adds the next layer of correlation back explicitly. Combined with an Ewald-style
splitting of the potential into a smooth long-range part (handled by an $O(N)$
fast-Fourier-transform mean field) and a short-range core (handled by discrete
collisions/ternary corrections), the method is verified against molecular
dynamics: for a hard potential the depth-1 (Enskog $g(r_c)$) correction reduces
the collision-rate error from 26.8% to 8.6% with no free parameters, and for a
soft potential the depth-2 (ternary) correction reproduces a density-bump
relaxation to within 0.04% of MD. The method is $O(N)$ for the collective part,
scales sublinearly on GPU, and is demonstrated on five long-range problems.
Limitations, including the unresolved depth-vs-error rate, are discussed.

---

## 1. Introduction

Molecular simulations of systems with long-range interactions face a familiar
tension. On one hand, the **direct simulation Monte Carlo** (DSMC) method
*assumes molecular chaos*: particles collide pairwise and independently, which
is exact only for dilute short-range gases. On the other hand, the **Vlasov /
mean-field** description captures collective forces but ignores the discrete
(granular) part of the interaction, which becomes important at finite density.

For **long-range soft potentials** — soft matter, charged colloids, dipolar
fluids, self-assembling systems — neither assumption is satisfactory: the mean
field is the correct *leading* order (collisions are a correction), yet the
corrections (ion pairing, ternary encounters, clustering) are precisely the
phenomena of interest.

A Boltzmann–Grad limit proof for stable radial potentials [ref: OpenAI Math #364]
organises the many-body evolution into **whole interaction components** and
shows that centering (subtracting the factorised part) makes the residual
correlation *non-percolating*. We build on this structure to construct a
**depth-truncated kinetic method** with the following ingredients:

1. **Potential-dependent zeroth order** — the depth-0 dynamics is *collisions*
   (DSMC) for hard potentials and *mean field* (Vlasov) for soft potentials.
2. **Ewald-style potential splitting** — the potential is split at its
   characteristic width $S$ into a smooth tail (mean field, $O(N)$ FFT) and a
   sharp core (discrete collisions/ternary).
3. **Depth-k correlation corrections** — each depth adds back the next
   connected-correlation component (Enskog $g(r_c)$ at depth 1, ternary at
   depth 2), instead of assuming it away.

The result is a single framework that interpolates between DSMC ($p{=}0$ hard),
the Vlasov approximation ($p{=}0$ soft), and exact MD ($p{\to}\infty$), with a
controllable truncation.

---

## 2. Method

### 2.1 Depth hierarchy

Let the interaction potential have range $S$. We define the depth-$p$ kinetic
solver as follows:

- **Hard/short-range** ($S$ comparable to the mean free path): depth 0 is DSMC
  with the exact scattering angle $\chi(b,g)$; depth 1 multiplies the collision
  rate by the contact pair correlation $g(r_c)$ (Enskog); depth 2 adds ternary
  (three-body) encounters.
- **Soft/long-range** ($S$ large): depth 0 is the Vlasov mean field; the binary
  collision term is *empty* (soft collisions are already mean-field-like), and
  the first non-trivial correction is the **ternary** term at depth 2.

### 2.2 Potential splitting

The potential is split at its width $S$:

$$V(r) = V_{\text{core}}(r) + V_{\text{tail}}(r), \qquad
V_{\text{core}} = V\,e^{-r^2/r_c^2},\quad
V_{\text{tail}} = V\,(1-e^{-r^2/r_c^2}),\quad r_c = S.$$

The tail is smooth and handled by the $O(N)$ FFT mean field:

$$F^{\text{mf}}(x) = -\nabla_x \int V_{\text{tail}}(|x-y|)\,n(y)\,dy.$$

The core is short-ranged and handled by discrete collisions (hard) or exact
three-body integration (soft, depth 2). This is the Ewald decomposition applied
dynamically, and it removes the double-counting of the short-range force that
otherwise appears when a full-potential mean field is combined with discrete
collisions.

### 2.3 Depth-k corrections

- **Depth 1 (hard)**: the DSMC collision rate is multiplied by the equilibrium
  pair correlation at contact, $g(r_c)$, measured from structure — *not* a free
  fit.
- **Depth 2 (soft)**: connected components of size 3 in the encounter graph
  (contact *and* approaching) are integrated exactly as three-body systems,
  rather than decomposed into pairwise scatterings.

---

## 3. Results

### 3.1 Hard potential: depth-1 (Enskog) correction

Two-dimensional WCA, collision rate at $\rho=0.3$:

| | rate error |
|---|---|
| depth 0 (molecular chaos, $g_2{=}0$) | +26.8% |
| depth 1 (× $g(r_c)$, no free parameter) | **+8.6%** |

The depth-1 correction closes two-thirds of the gap with **no fitted
parameters** — the pair correlation is a measured structural input.

### 3.2 Soft potential: depth-2 (ternary) correction

Two-dimensional Gaussian repulsion, density-bump relaxation, split radius
$r_c = S$:

| solver | centre-density change |
|---|---|
| MD (truth) | −20.06% |
| Vlasov (depth 0) | −2.19% |
| **Vlasov + ternary (depth 2)** | **−20.02% (matches MD 0.04%)** |

The ternary correction is essential for soft potentials; the binary $\chi$
term is *empty* (verified: depth 1 = depth 0).

### 3.3 Cost scaling

Soft long-range potential, single Vlasov step (RTX 2060, CuPy):

| $N$ | time/step |
|---|---|
| $10^5$ | 5.7 ms |
| $10^6$ | 13.8 ms |
| $10^7$ | **29.4 ms** |

Sublinear scaling: the cost is dominated by the FFT (independent of $N$), so the
collective part is essentially free at large $N$, where naive MD
($O(N\rho S^2)$) becomes prohibitive (50–1700× slower).

### 3.4 Applications (five directions)

| problem | core result |
|---|---|
| quasi-stationary states | non-thermal Fermi–Dirac (kurtosis 2.67 vs Gaussian 3.0) |
| symmetric electrolyte | ion pairing $g_{+-}(0.15)=1.37$ |
| SALR self-assembly | cluster size ≈ 1.5–2 × repulsion range |
| dipolar fluid | demagnetisation + chain formation |
| long-range nucleation | spinodal (no barrier for pure attraction) |

---

## 4. Discussion

**Advantages.** The method unifies DSMC, Vlasov, and MD under one depth
parameter; the zeroth order is chosen automatically by the potential range; and
the $O(N)$ mean field with sublinear GPU scaling makes long-range soft matter
tractable at $N \sim 10^7$, where MD is prohibitive.

**Limitations (stated honestly).**

1. **The depth-vs-error rate is not established.** The source paper's bound
   $\lambda = CT/\sqrt{L}$ requires $L > (CT)^2 e^{40}$ (a proof relaxation),
   which is unusable at finite resolution. Empirically the corrections converge
   (depth 2 matches MD), but a clean rate remains open.
2. **The depth-k corrections are known physics** (Enskog, ternary); the novel
   part is the *framework* (potential-dependent zeroth order + systematic depth
   truncation + potential splitting), not the individual corrections.
3. **Speedup is measured against a naive MD implementation**, not a production
   Ewald/PB solver.

---

## 5. Conclusion

We have constructed and verified a depth-truncated kinetic method for
long-range interacting systems. Its zeroth order is set by the potential range,
correlations are added back through a systematic depth hierarchy, and an
Ewald-style potential splitting gives an $O(N)$, GPU-friendly collective part.
The method reproduces MD to 0.04% on a soft-potential benchmark and reduces a
hard-potential collision-rate error from 26.8% to 8.6% with no fitted
parameters. The principal open problem is the depth-vs-error rate.

---

## Notes to self (not for submission)

- The "incomplete relaxation" result (QSS, Lynden-Bell) is **statistical
  mechanics**, a better fit for PRE/JSTAT than Molecular Simulation. Consider a
  separate paper, or drop it here.
- Frame the novelty as the **framework**, not the corrections.
- Need: a production-MD comparison (Ewald) to strengthen the speedup claim.
- The rate remains the weakest point; state it explicitly rather than hiding it.
