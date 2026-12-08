# Python API

## Integrable deformation API

`kaleidocycle.integrable` is the canonical implementation of the manuscript
in `Integrable deformations of kaleidocycles/`. It uses one period of Cayley
curvatures `kappa[n] = 2 tan(phi[n]/2)` and an explicit monodromy sign:

- `sign=1`: `x[n+N] = x[n]` (oriented);
- `sign=-1`: `x[n+N] = -x[n]` (anti-oriented).

Do not pass curvature angles directly to a function whose argument is named
`curvatures`; convert them with `cayley_curvatures()` first.

### Coordinates and reconstruction

| API | Purpose |
| --- | --- |
| `curvature_angles`, `cayley_curvatures` | Convert between `kappa` and the signed angle `phi`. |
| `twisted_shift` | Evaluate finite sequences with periodic or anti-periodic boundary conditions. |
| `curvature_weights` | Compute `D[n] = 1 + kappa[n]^2/4`. |
| `reconstruct_framed_polygon` | Reconstruct `F`, vertices, tangents, normals, and binormals by the discrete Frenet equation. |
| `framed_polygon_from_binormals` | Validate a constant-torsion binormal cycle and extract `kappa`, `mu`, the sign, and its frame. |
| `FramedPolygon` | Immutable reconstruction result with closure and monodromy residuals. |

`binormals` must include the terminal signed copy, so its shape is `(N+1, 3)`.
Curvature arrays contain one period and therefore have shape `(N,)`.

The algebraic examples `analytic_acute_eleven_binormals()` and
`analytic_nine_binormals(oriented)` return reflection-symmetric rings.
The eleven-hinge ring has \(\cos\mu=7/25\) and one curvature sign change
per twisted period. The nine-hinge unknots have one or two half-twists.

### Flows and compatible lifts

| API | Equation or result |
| --- | --- |
| `mkdv1_field` | `kappa_dot[n] = D[n](kappa[n+1]-kappa[n-1])/2`. |
| `mkdv2_field` | The second commuting polynomial mKdV field. |
| `mkdv_hierarchy_field` | Any positive hierarchy field `X^(order)`; orders 1 and 2 share the explicit implementations above. |
| `hierarchy_orbit_jacobian` | Columns `X^(1), ..., X^(count)` of the multi-time orbit-map Jacobian; defaults to the `N`-field Cayley--Hamilton bound. |
| `sine_gordon_potential` | Unique anti-periodic `u` satisfying `phi[n]=u[n-1]-u[n]`. |
| `sine_gordon_field` | Semi-discrete sine--Gordon field; requires `sign=-1`. |
| `negative_hierarchy_field(kappa, order, mu)` | Anti-periodic source hierarchy at arbitrary positive order. Order 1 agrees with sine–Gordon. |
| `negative_hierarchy_hamiltonians(kappa, count, mu)` | Coefficients of the source Hamiltonian through order \(-\mathrm{count}\), in the same normalisation as the field. |
| `lift_coefficients` | Moving-frame vertex and angular velocities `(v[n], w[n])` for `mkdvN`, `negativeN`, and sine–Gordon. |
| `recursion_operator`, `scalar_lax_vector` | The recursion operator `R^[h] f` with a fixed primitive `h`, and the Lax vectors `W[n][f, h](nu)` with `W[n+1] - L[n+1](nu)^T W[n] = ((R^[h] - 2 cos nu) f)[n+1] / D[n+1] e3`. |
| `hierarchy_scalar_data` | The pair `(f, h)` of the `order`-th positive flow at a torsion angle, with `R^[h] f = 2 cos(mu) f + X^(order)`; its Lax vector is the angular lift returned by `lift_coefficients`. |
| `lifted_velocities` | World-coordinate vertex and binormal velocities, including the terminal value. |
| `integrate_curvature_flow` | DOP853 integration sampled at user-provided times. |
| `IntegrableEvolution` | Curvature history, arbitrary spectral/Hamiltonian histories, and lazy frame reconstruction. |

For an anti-oriented ring, `flow="negative2"` selects the second negative flow in
`curvature_flow`, `integrate_curvature_flow`, `lift_coefficients`, and
`lifted_velocities`. Replace the index with the required positive order. The
implementation expands the transported unit source axis in
\(\epsilon=2(1-\cos\eta)\), fixing the integration constants by anti-periodicity
and the unit-length condition. The lift uses the manuscript's rational time
matrix. High Taylor orders and torsion angles close to zero can lose precision
in the coefficients of the lift.

`EllipticFamily.axial_coordinates(phase, torsion_angle=...)` returns one row
of cylindrical coordinates \((R,\theta,z)\) per vertex, including the terminal
vertex, for \(0<m\le N/2\). Azimuth is unwrapped. Omitting the angle gives the
axial closure branch. Set it explicitly to measure both the height increment
and the rotation of an open screw orbit.

For a nonresonant winding \(0<m<N/2\), use
`family.edge_coplanarity_polynomial(d)` for edges \(0,d\), with
\(2\leq d\leq N-2\). Its NumPy `Polynomial.coef` contains the constant,
linear and quadratic coefficients in \(X=\mathrm{sn}^2(u+(d+1)\delta/2;k)\).
The polynomial is the scalar triple product of the edge directions and their
displacement multiplied by the positive denominator specified in the method.
`family.coplanar_edge_phases(d)` returns candidate phases in one interval
\([0,2K)\). At each candidate the finite segments can still be disjoint.
For example, the eleven-hinge \(T(2,5)\) family has one coplanarity root
near \(X=0.721123\) for edges 0 and 3, realized at two phases.

```python
from kaleidocycle import closed_elliptic_family

family = closed_elliptic_family(11, winding=5, level=2)
print(family.edge_coplanarity_polynomial(3).coef)
print(family.coplanar_edge_phases(3))
```

The routines use double precision. The Jacobi manuscript gives rational
root enclosures and separate segment inequalities for its eight finite
torus-knot examples.

### Critical circles

Modulo rotations, the regular closed torsion-critical configurations with
`N >= 7` hinges are exactly the circles `Gamma_{m,j}` with
`3 <= m <= N - 3` and `1 <= j < min(m, N - m) / 2`; the monodromy sign is
`(-1)^m`.

| API | Purpose |
| --- | --- |
| `critical_circles(N, sign=None)` | The complete list, ordered by `(m, j)`; empty for `N <= 5`. For `N = 6` it is the classical Kaleidocycle `Gamma_{3,1}` alone, which is the whole anti-oriented configuration space. |
| `critical_circle(N, m, j)` | One circle: the cn family at the `j`-th closing modulus for `m < N/2`, the right-angle circle for `m = N/2`, and the mirror image of `Gamma_{N-m,j}` for `m > N/2`. |
| `CriticalCircle` | `winding`, `level`, `sign`, `modulus`, `torsion_angle`, `kind` (`"acute"`, `"right"`, `"obtuse"`), `inertia = (N - m - 3, m - 3, 1)`, `is_local_minimum` (`m = 3`), `is_local_maximum` (`m = N - 3`), `mirror`, and `curvatures(phase)`, `configuration(phase)`. |
| `EllipticFamily.axial_angles`, `EllipticFamily.closing_angle_lift` | The angles swept by the edges about the axis and the closing angle `Theta = -sum(alpha)`, in closed form. `Theta` decreases strictly from `0` to `-m pi` in the modulus, and `Theta = -2 pi j` at the `j`-th closing modulus, where `j` is the number of turns about the axis. `closing_moduli` solves this equation; with `I = 4 k^2 (1 - k^2) (sn(delta) / dn(delta))^4` in closed form its roots are correct to about `1e-15` up to `N = 60`. |
| `restricted_jacobi_inertia` | Inertia of the Jacobi operator on the complement of `grad E1`: `(m - 1, N - m - 1, 1)` on the cn family with `0 < m < N/2`, with radical spanned by `X^(1)`. |

```python
from kaleidocycle import critical_circles

for circle in critical_circles(11, sign=-1):
    print(circle.winding, circle.level, circle.kind,
          circle.torsion_angle, circle.inertia)
```

`python scripts/verify_critical_circles.py` checks closure, criticality, the
Hessian inertia, the axial winding and `<V, A> = N` on every circle for a
range of `N`, and repeats the random search behind the six-hinge theorem.

### Hamiltonian and variational structure

| API | Purpose |
| --- | --- |
| `first_hamiltonian` | `E1 = sum(log(D[n]))`. |
| `second_hamiltonian` | `E2 = sum(kappa[n] kappa[n+1])/2`. |
| `spectral_integrals`, `spectral_integral_gradients` | Coefficients `I_j` of the logarithmic twisted-Floquet expansion and their gradients. |
| `hierarchy_hamiltonians`, `hierarchy_hamiltonian_gradients` | Hamiltonians `E_j` obtained from the Chebyshev/binomial combination in the paper. |
| `twisted_trace_polynomial` | Coefficients of `P(lambda)` in `Delta_sigma(zeta) = lambda^(-N/2) P(lambda)`, `lambda=zeta^2`. |
| `spectral_curve_diagnostics` | Branch polynomial, closed-curve singular-factor check, normalised genus, reciprocal quotient genus, and Prym dimension. |
| `SpectralCurveDiagnostics` | Immutable result returned by `spectral_curve_diagnostics`. |
| `poisson_operator`, `poisson_bracket` | `P = D(S-S^-1)D` and its bracket. |
| `variational_u` | `U[n] = D[n] kappa[n-1] kappa[n+1] - kappa[n]^2`. |
| `recurrence_multiplier` | Least-squares `lambda` for the three-term recurrence. |
| `critical_torsion_cosine` | Recover `c` from a nonzero critical curvature sequence. |
| `critical_multiplier` | Evaluate the critical-locus identity `lambda = 2*c + E2/N`. |
| `variational_recurrence_residual` | Residual of `D[n](kappa[n-1]+kappa[n+1]) = lambda kappa[n]`. |
| `qrt_invariant` | Biquadratic invariant of the recurrence. |
| `kinematic_residuals` | Residuals of the two identities between consecutive tangents and hinge directions on which the criticality proof rests. |
| `height_vector` | Least-squares `V` with `<V, B[n]> = kappa[n]` and its residual; the residual vanishes exactly at torsion-critical configurations. |
| `hinge_plucker_matrix`, `hinge_line_complex`, `LineComplex` | Pluecker vectors `(B[n], gamma[n] x B[n])` of the hinge lines and their singular values: rank five (one linear line complex, one state of self-stress) at a critical ring, rank six otherwise. |
| `kirchhoff_constant`, `critical_wrench` | Closed formulas `W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V` and the self-stress `(W - c V, s V)`. |
| `stationary_angular_velocity` | `F[n](w2[n] - lambda w1[n])`, constant and equal to `-s^2 V` on the stationary recurrence. |
| `twisted_holonomy`, `closing_defect` | The rotation `F[N](nu) H_sigma` of the chain with the same curvature and torsion angle `nu`, and the defect `D(nu) = 3 - tr Hol(nu) = 4 - sigma Delta_sigma(exp(i nu/2))^2`, conserved by every flow. |
| `closing_defect_derivatives`, `closing_order` | Taylor data of the defect at a torsion angle. The order of vanishing is `0` without frame monodromy, `2` with it, and at least `4` exactly for closed rings, where `D''''/24` is the squared vector area. |
| `vector_area`, `vector_area_velocity` | Vector area `(1/2) sum gamma[n] x gamma[n+1]` of the centre line and its rate of change for given vertex velocities; the rate vanishes for the lifted velocities of every flow. |
| `holonomy_axis` | Axial vector of the twisted holonomy at a source angle `eta`, carried into the moving frames: `a[n+1] = L[n+1](eta)^T a[n]`, `a[n+N] = H_sigma a[n]`. |
| `closing_defect_gradient`, `closing_defect_field` | Exact gradient `2 a[n,3] / D[n]` of `D(eta)` and the generating flow `a[n,2] + kappa[n] a[n,1] / 2`, the Hamiltonian field of `-D(eta) / (4 sin eta)`. The defects at different angles are in involution. |
| `generating_lax_vector`, `generating_lift` | Lax vectors of the generating flow of a transported sequence, with a simple pole at `cos(nu) = cos(eta)`, and the lift `(v[n], w[n])` of the flow of `D(eta)` at a torsion angle. At `eta = 0` and `a[n] = (cos u[n], sin u[n], 0)` this is the sine–Gordon lift up to the factor `-2 (1 - cos mu)`. |
| `stationary_lax_vector`, `stationary_invariant` | The stationary Lax vector `a[n](nu) = (lambda - 2 cos nu - kappa[n] kappa[n+1]/2, cos nu kappa[n] - kappa[n+1], sin nu kappa[n])`, transported at every angle exactly on the recurrence, and the invariant `J` with `|a[n](nu)|^2 = (lambda - 2 cos nu)^2 + 4 (J - 1)`. Its generating flow is `-X^(1)`, and it spans the axis of the twisted holonomy at every angle. |
| `flow_proportionality` | Constants `beta[j]` with `X^(j) = beta[j] X^(1)` on the recurrence: the Taylor coefficients of `(1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2)`, so `beta = 1, lambda, lambda^2 - 2 (J - 1), ...`. |
| `sine_gordon_proportionality`, `closing_defect_proportionality` | The constants `r` with `X^sG = r X^(1)` (`r = -(1 - cos mu) / chi`, `a[n](0) = -2 chi (cos u[n], sin u[n], 0)`) and with `closing_defect_field(eta) = r X^(1)`. |
| `stationary_axis`, `StationaryAxis` | Axis `V = F[n] a[n](mu) / s` and moment `W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V` of a chain, closed or not, whose curvature solves the recurrence: `<V, B[n]> = kappa[n]`, `s^2 |V|^2 = (lambda - 2c)^2 + 4 (J - 1)`, `<W, V> = 2 (lambda - 2c)`. On a critical ring `<V, A> = N` for the vector area `A`. |
| `axial_advance` | `N (lambda - 2c) - E2`, which is `s <gamma[N] - gamma[0], V>` for a chain with frame monodromy; the chain closes exactly when it vanishes. |
| `axial_projection`, `AxialProjection`, `axial_angles` | Radius vectors `h[n]` from the axis and the angles `alpha[n]` swept by the edges about it, from the chain and in closed form: `cot alpha[n] = (4 I + c v^2 b[n]) / (v (2 I + xi b[n]))` with `I = 4 (J - 1)`, `xi = lambda - 2c`, `v = |V|`, `b[n] = kappa[n] kappa[n+1]`. On the cn families every angle lies in `(0, pi)` and the closing angle is `-sum(alpha)`. `excess=` supplies `I` when it is known in closed form; the default `4 (J - 1)` loses digits when `J` is close to 1. |

`bending_energy()` now treats a one-dimensional input as Cayley curvature and
returns `E1`. Its two-dimensional tangent-vector form evaluates the equivalent
angle expression.

## Legacy API inventory

This document captures every callable routine in the legacy Mathematica, Maple, and MATLAB sources so we can plan the Python rewrite without missing features. Each entry lists the current responsibility, important inputs/outputs, and the Python module that will eventually absorb the logic.

## Mathematica (`Kaleidocycle.m`)

| Routine | Purpose & I/O | Planned Python Target |
| --- | --- | --- |
| `Setup[n, ori, sl, freeangle]` | Allocates hinge vectors, global constraint lists, and energy expressions; inputs are counts/flags, outputs are global symbols side effects. | `kaleidocycle.geometry.setup` |
| `RndH[]` | Builds deterministic random initial points for solver variables (returns list of substitution rules). | `kaleidocycle.geometry.initialization` |
| `MKn[target, localop, opts]` | Wrapper around `FindMinimum`/`NMinimize` to solve constrained problems and print solutions; returns solver result. | `kaleidocycle.solvers.optimize_cycle` |
| `M2B[M]` | Converts centre-line segment list into normalized binormal frame. | `kaleidocycle.geometry.frames` |
| `Tw[B]` | Computes total twist from binormals; accepts hinge/binormal arrays, returns scalar twist. | `kaleidocycle.analysis.twist` |
| `TwM[M]` | Applies `M2B` then `Tw` to measure torsion of a centre-line. | `kaleidocycle.analysis.twist` |
| `Dipole[C, P]` | Evaluates dipole energy between hinge directions and positions. | `kaleidocycle.energies.dipole` |
| `PrintSol[sol]` | Formats solver output listing twist, writhe, energies. | `kaleidocycle.reporting.console` |
| `Disp[sol, width, matform]` | Produces `Graphics3D` panels of the kaleidocycle; returns graphic. | `kaleidocycle.visualization.solids` |
| `Lwrithe[u, eps]` | Local writhe measure for four points (returns signed angle). | `kaleidocycle.analysis.writhe` |
| `Writhe[M]` | Global writhe accumulation across the curve. | `kaleidocycle.analysis.writhe` |

## Maple (`Kaleidocycle.mpl`)

### Indexing & Setup

| Routine | Purpose & I/O | Planned Python Target |
| --- | --- | --- |
| `h(i, j)` / `p(i)` / `q(i)` | Symbol builders for hinge, primal, and dual Maple variables. | `kaleidocycle.symbolics.naming` |
| `setupK(EndPoint, variableTorsion)` | Core Maple setup: declares globals (`N`, constraints) and seeds hinge/centre-line arrays. | `kaleidocycle.geometry.setup` |
| `fix_global(variableTorsion)` | Applies endpoint and torsion fixing rules to remove rigid motion. | `kaleidocycle.constraints.symmetry` |
| `infoX(X1, B1)` | Reports curvature, torsion, writhe for a given configuration and returns `(X, B, T, K)`. | `kaleidocycle.reporting.console` |
| `clean_eqs(eqlist)` | Deduplicates/algebraically simplifies constraint sets. | `kaleidocycle.constraints.algebra` |

### Sampling, Search & Feasibility

| Routine | Purpose & I/O | Target |
| --- | --- | --- |
| `modN(a)` / `signed_modN(L, i)` | Periodic index helpers (with orientation awareness). | `kaleidocycle.geometry.indexing` |
| `rnd2sp()` / `rndips()` / `rndip(eqn)` | Random initializers for hinge directions and solver seeds. | `kaleidocycle.geometry.initialization` |
| `find(cn, target, vars)` | High-level solver orchestrator that iterates over constraints. | `kaleidocycle.solvers.dispatch` |
| `MPinv(A, eps)` | Moore–Penrose pseudoinverse wrapper with tolerance. | `kaleidocycle.linear_algebra.linalg` |
| `newton(eqlist, vlist, J, ip0, max_iter)` | Newton iteration for constraint solving with manual Jacobians. | `kaleidocycle.solvers.newton` |
| `subdiv(B)` / `mirror(B)` / `involution(B)` / `negativeTwist(B)` / `reverse(B)` | Geometry transforms applied to binormal sequences (refine, mirror, invert). | `kaleidocycle.geometry.transforms` |
| `feasible(B, verbose, total)` | Validates current binormal set against constraints, optionally printing stats. | `kaleidocycle.constraints.validation` |
| `closestsol(U, u, istart, iend)` / `dist(diff)` | Helpers for selecting closest solution candidates using norms. | `kaleidocycle.solvers.search` |

### Energies & Invariants

| Routine | Purpose & I/O | Target |
| --- | --- | --- |
| `cos_invariant(K, mKdV)` | Computes cosine-based invariants from curvature list. | `kaleidocycle.analysis.invariants` |
| `elastic_energy2(T, d)` / `elastic_energy(T, d)` | Elastic energies on tangent fields (squared angle vs. log energy). | `kaleidocycle.energies.elastic` |
| `torsion_energy(B)` / `torsion_energy2(B)` | Two torsion metrics mirroring Mathematica energies. | `kaleidocycle.energies.torsion` |
| `dipole_energy(B, X0)` / `coulomb_energy(X, a)` | Long-range interaction energies; inputs are frames or centres. | `kaleidocycle.energies.long_range` |

### Curvature, Writhe & Axes

| Routine | Purpose & I/O | Target |
| --- | --- | --- |
| `curvature_recursion(K)` / `curvature_recursion_T(T)` | Recurrence relations linking curvature samples. | `kaleidocycle.geometry.curvature` |
| `lwrithe(u)` / `lwrithe2(u)` | Local writhe integrals for four-point windows. | `kaleidocycle.analysis.writhe` |
| `sangle(u, v, w)` / `sarea(U)` | Spherical angle/area helpers. | `kaleidocycle.analysis.spherical` |
| `writhe(C)` / `Tw(B)` / `TwX(X)` / `torsion(B)` / `axis(B, K)` | Global writhe/twist/torsion metrics and axis reconstruction. | `kaleidocycle.analysis` |

### Frame Transformations

| Routine | Purpose & I/O | Target |
| --- | --- | --- |
| `B2T(B, normalise)` / `B2K(B, T0, signed)` / `B2K2(B)` | Convert binormals into tangents and curvature angles. | `kaleidocycle.geometry.frames` |
| `B2X(B)` / `X2T(X)` / `T2B(T)` / `X2B(X)` | Map between binormal, tangent, and spatial coordinates. | `kaleidocycle.geometry.frames` |
| `match_sgn(...)` / `B2N(B)` / `K2B(K)` | Sign/orientation alignment and curvature-to-binormal conversion. | `kaleidocycle.geometry.transforms` |

### Theta-Based Parametrizations & Visualization

| Routine | Purpose & I/O | Target |
| --- | --- | --- |
| `periodic_theta(...)` | Periodic theta-function helper for analytic solutions. | `kaleidocycle.analysis.theta` |
| `coords(...)` / `coordsTrefoil(...)` | Construct spatial coordinates from analytic expressions. | `kaleidocycle.geometry.parametric` |
| `vis(...)` / `visTet(...)` / `visBand(...)` | Maple 3D visualization wrappers. | `kaleidocycle.visualization.solids` |
| `sweepTorus(...)` / `dispCurve(...)` / `dispBd(...)` / `apex(...)` / `tetsheet(...)` / `drawtrig(...)` / `paper_model(...)` | Specialized plotting routines and printable nets. | `kaleidocycle.visualization` |
| `signed_list(...)` | Applies orientation-aware signs to sequences (used by visualization). | `kaleidocycle.geometry.indexing` |

### Angle Transforms & Animation

| Routine | Purpose & I/O | Target |
| --- | --- | --- |
| `K2omega(K)` / `omega2K(omega)` / `K2theta(K)` / `theta2K(theta)` | Convert between curvature and auxiliary angle parameterizations. | `kaleidocycle.analysis.transforms` |
| `diffX(...)` / `sGmoveX(...)` / `diffB(...)` / `sGmoveB(...)` | Discrete sine-Gordon moves on X/B frames. | `kaleidocycle.simulation.sine_gordon` |
| `project_sol(...)` | Projects iterates back into the constraint manifold. | `kaleidocycle.solvers.projection` |
| `anim_step(...)` / `anim_rnd(...)` / `anim_dd(...)` / `anim_ddX(...)` / `anim_load(filename)` | Animation builders (stepwise, random, data-driven, loader). | `kaleidocycle.animation.builder` |
| `clean_anim(S, eps, twistFix, Xs)` / `sort_anim()` / `fix_rot(Bs1, Ts1)` | Post-processing for animation sequences (cleaning, ordering, alignment). | `kaleidocycle.animation.processing` |
| `disp_anim(Vs, func)` / `XYZ(v, z, r, y, N, t)` | Display helpers returning point clouds or animated plots. | `kaleidocycle.visualization.anim` |

## MATLAB (`matlab/`)

| Routine | Purpose & I/O | Planned Python Target |
| --- | --- | --- |
| `Kaleidocycle.m` (script) | Full optimization workflow: symbol setup, constraint export, objective wiring, frame stepping. | `examples/optimization_notebook.ipynb` & CLI wrappers |
| `advance(x, eps)` | Applies sine-Gordon evolution to hinge array (`x` vector) to seed next frame. | `kaleidocycle.simulation.sine_gordon` |
| `curvature(x)` | Computes signed curvature angles from hinge vectorization. | `kaleidocycle.geometry.curvature` |
| `dispK(sol)` | MATLAB visualization of strips from hinge data. | `kaleidocycle.visualization.solids` |
| `energy_bend(sol)` | Bending energy of mid-axis (log form). | `kaleidocycle.energies.elastic` |
| `energy_dipole(sol)` | Dipole energy computed via pairwise sums over centre points. | `kaleidocycle.energies.long_range` |
| `gen_constr(x)` + `ft_1`..`ft_4` | Symbolic constraint and gradient evaluators for fmincon (and helper chunks). | `kaleidocycle.constraints.symbolic` |
| `hessfinal(X, lambda)` | Aggregates Lagrange multipliers with symbolic Hessians. | `kaleidocycle.solvers.multipliers` |
| `localWrithe(u1,u2,u3,u4)` / `writhe(centre)` | Local/global writhe utilities identical to Mathematica versions. | `kaleidocycle.analysis.writhe` |
| `prevstep_constr(X)` | Adds step-size proximity constraint relative to previous frame. | `kaleidocycle.constraints.temporal` |
| `rndX(n)` | Random hinge initializer for MATLAB optimizers. | `kaleidocycle.geometry.initialization` |
| `twist(x)` | Half-twist plus writhe calculation; uses `writhe`. | `kaleidocycle.analysis.twist` |
| `pathdef()` | MATLAB search-path generator (reference only; no Python port required). | _Not planned_ |

All routines above now have an explicit Python destination so contributors can track migration progress and avoid duplicating work.
