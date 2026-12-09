# Python API

## Integrable deformation API

The integrable structure of *Integrable deformations of Kaleidocycles* is
implemented in six modules; import from them directly.

| Module | Contents |
| --- | --- |
| `kaleidocycle.integrable` | Curvature coordinates, reconstruction, the mKdV hierarchy and its lifts, Hamiltonians and the spectral curve. |
| `kaleidocycle.stationary` | The stationary recurrence as one object, `Stationary`, and the axis of a chain, `ChainAxis`. |
| `kaleidocycle.holonomy` | The twisted holonomy, the closing defect and its generating flow, the vector area. |
| `kaleidocycle.line_complex` | Height vector, Kirchhoff constant, self-stress and the line complex of the hinges. |
| `kaleidocycle.elliptic` | The cn families, the closing moduli and the critical circles `Gamma_{m,j}`; the second variation of the torsion; the continuum constants. |
| `kaleidocycle.examples` | Explicit rings: torus knots and the algebraic nine- and eleven-hinge examples. |

Everything uses one period of Cayley curvatures `kappa[n] = 2 tan(phi[n]/2)`
and the monodromy sign `sign`, a required keyword argument wherever it is not
read from the data:

- `sign=1`: `x[n+N] = x[n]` (oriented);
- `sign=-1`: `x[n+N] = -x[n]` (anti-oriented).

Curvature arrays have shape `(N,)`; binormal arrays include the terminal value
`B[N] = sign * B[0]` and have shape `(N+1, 3)`.  Do not pass bending angles to
an argument named `curvatures`; convert them with `cayley_curvatures()`.

A flow is a non-zero integer `j`.  For `j >= 1` it is the positive mKdV field
`X^(j) = P grad E_j`, with `P = D (S - S^-1) D`; for `j <= -1` it is the
negative field `X^(j)`, defined for anti-oriented rings and depending on the
torsion angle `mu`, and `X^(-1)` is the semi-discrete sine–Gordon flow.  Every
function that takes a flow takes this integer.

### Coordinates and reconstruction

| API | Purpose |
| --- | --- |
| `curvature_angles`, `cayley_curvatures` | Convert between `kappa` and the signed angle `phi`. |
| `twisted_shift(values, offset, *, sign)` | Shift along the first axis with periodic or anti-periodic boundary conditions. |
| `curvature_weights` | `D[n] = 1 + kappa[n]^2/4`. |
| `rotation_1`, `rotation_3` | The rotations of the transfer matrix `L[n](nu) = R_1(nu) R_3(phi[n])`. |
| `reconstruct_framed_polygon(curvatures, torsion_angle, *, sign, initial_frame=None)` | Frames `F[n+1] = F[n] L[n+1](mu)`, vertices, tangents, normals and binormals by the discrete Frenet equation. |
| `framed_polygon_from_binormals(binormals, *, sign=None)` | Validate a constant-torsion binormal chain and extract `kappa`, `mu`, the sign (read from the terminal row unless given) and the frames. |
| `FramedPolygon` | Immutable reconstruction with `closure_residual` and `monodromy_residual`. |

### Flows and compatible lifts

| API | Equation or result |
| --- | --- |
| `hierarchy_field(curvatures, j, *, sign, torsion_angle=None)` | The velocity `X^(j)`.  `X^(1)[n] = D[n](kappa[n+1] - kappa[n-1])/2`; `X^(2)` is the second commuting polynomial field; the negative fields need `sign=-1` and the torsion angle. |
| `hierarchy_orbit_jacobian(curvatures, count=None, *, sign)` | Columns `X^(1), ..., X^(count)` of the Jacobian of the multi-time orbit map; the default count is the Cayley–Hamilton bound `N`.  Each field is computed once. |
| `sine_gordon_potential(curvatures, *, sign)` | The unique anti-periodic `u` with `phi[n] = u[n-1] - u[n]`; requires `sign=-1`. |
| `negative_hierarchy_hamiltonians(curvatures, count, torsion_angle, *, sign)` | The Hamiltonians of `X^(-1), ..., X^(-count)`, in the normalisation of the fields. |
| `lift_coefficients(curvatures, torsion_angle, *, flow, sign)` | Moving-frame vertex and angular velocities `(v[n], w[n])` of the flow. |
| `recursion_operator`, `scalar_lax_vector` | The recursion operator `R^[h] f` with a fixed primitive `h`, and the Lax vectors `W[n][f, h](nu)` with `W[n+1] - L[n+1](nu)^T W[n] = ((R^[h] - 2 cos nu) f)[n+1] / D[n+1] e3`. |
| `hierarchy_scalar_data(curvatures, flow, torsion_angle, *, sign)` | The pair `(f, h)` of a positive flow with `R^[h] f = 2 cos(mu) f + X^(j)`; its Lax vector is the angular lift. |
| `lifted_velocities(configuration, *, flow)` | World-coordinate vertex and binormal velocities, including the terminal value. |
| `integrate_curvature_flow(curvatures, torsion_angle, times, *, flow, sign, initial_frame=None)` | DOP853 integration sampled at the given times, increasing or decreasing. |
| `IntegrableEvolution` | Curvature history, spectral and Hamiltonian histories, and lazy frame reconstruction (`configuration(i)`, `configurations()`). |

The negative fields expand the transported unit source axis in
`epsilon = 2 (1 - cos eta)`, fixing the integration constants by
anti-periodicity and the unit-length condition; the lift uses the paper's
rational time matrix.  High orders and torsion angles close to zero can lose
precision in the coefficients of the lift.

### Hamiltonian and spectral structure

| API | Purpose |
| --- | --- |
| `first_hamiltonian` | `E1 = sum(log(D[n]))`, the bending energy. |
| `second_hamiltonian(curvatures, *, sign)` | `E2 = sum(kappa[n] kappa[n+1])/2`. |
| `spectral_integrals`, `spectral_integral_gradients` | Coefficients `I_j` of the logarithmic twisted-Floquet expansion and their gradients. |
| `hierarchy_hamiltonians`, `hierarchy_hamiltonian_gradients` | Hamiltonians `E_j` from the Chebyshev/binomial combination of the paper, with `X^(j) = P grad E_j`. |
| `twisted_trace_polynomial` | Coefficients of `P(lambda)` in `Delta_sigma(zeta) = lambda^(-N/2) P(lambda)`, `lambda = zeta^2`. |
| `spectral_curve_diagnostics` | Branch polynomial, closed-curve singular-factor check, normalised genus, reciprocal quotient genus and Prym dimension.  The factor `(lambda^2 - 2 c lambda + 1)^4` is removed in the Chebyshev basis of `s = (lambda + 1/lambda)/2`, where the division is well conditioned; the relative remainder is linear in the closure error. |
| `SpectralCurveDiagnostics` | Immutable result of `spectral_curve_diagnostics`. |
| `poisson_operator`, `poisson_bracket` | `P = D(S - S^-1)D` and its bracket. |

### The stationary recurrence

A sequence `kappa` with multiplier `lambda` solves the stationary recurrence

    D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n]

exactly when the stationary Lax vector

    a[n](nu) = (lambda - 2 cos nu - kappa[n] kappa[n+1]/2,
                cos nu kappa[n] - kappa[n+1],
                sin nu kappa[n])

is transported, `a[n+1] = L[n+1](nu)^T a[n]`, at one and then every angle.
Its squared length is `(lambda - 2 cos nu)^2 + 4 (J - 1)` with the invariant
`J = D[n] D[n+1] - lambda kappa[n] kappa[n+1] / 4`, and its generating flow is
`-X^(1)`.  The twisted-periodic solutions are the critical points of
`E2 - lambda E1`; on a closed ring they are the torsion-critical rings, and
the closing relation is `lambda = 2 cos(mu) + E2 / N`.

`Stationary(curvatures, multiplier, *, sign, excess=None)` holds one sequence
and multiplier; nothing is assumed about closure.
`Stationary.from_curvatures(curvatures, *, sign)` takes the least-squares
multiplier, and `EllipticFamily.stationary(phase)` supplies the closed forms
of a cn family.

| Member | Meaning |
| --- | --- |
| `residual` | `D[n](kappa[n-1] + kappa[n+1]) - lambda kappa[n]`. |
| `invariants`, `invariant`, `excess` | The values `J[n]`, which agree on a solution (the QRT invariant), the invariant `J`, and `I = 4 (J - 1)`, computed as the mean of `(kappa[n] - kappa[n+1])^2 + (2 - lambda) b[n] + b[n]^2 / 4` with `b[n] = kappa[n] kappa[n+1]`, without the cancellation of `J - 1`. |
| `torsion_angle` | The angle `mu` with `lambda = 2 cos(mu) + E2 / N`: the torsion angle of a closed ring with these curvatures. |
| `lax_vector(nu)` | The rows `a[n](nu)`. |
| `beta(count)` | Constants with `X^(j) = beta[j] X^(1)` on a twisted-periodic solution: the Taylor coefficients of `(1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2)`, so `beta = 1, lambda, lambda^2 - 2 (J - 1), ...`; they are constant along a critical circle. |
| `sine_gordon_ratio(mu)` | `r` with `X^(-1) = r X^(1)`: `r = -(1 - cos mu) / chi`, where `a[n](0) = -2 chi (cos u[n], sin u[n], 0)`. |
| `closing_defect_ratio(eta)` | `r` with `closing_defect_field(eta) = r X^(1)`. |
| `axial_advance(mu)` | `N (lambda - 2c) - E2`, which is `s <gamma[N] - gamma[0], V>` for a chain with frame monodromy; the chain closes exactly when it vanishes. |
| `axial_angles(mu)` | The angles `alpha[n]` swept by the edges about the axis, in closed form: `cot alpha[n] = (4 I + c v^2 b[n]) / (v (2 I + xi b[n]))` with `xi = lambda - 2c` and `v = |V|`.  For `I > 0` every angle lies in `(0, pi)`; `F[N] H_sigma^-1` (with `F[0]` the identity) is the rotation about `V` through `sum(alpha)`, and the closing angle is `Theta = -sum(alpha)`. |
| `jacobi_operator()`, `restricted_inertia()` | The Jacobi operator `Hess(E2 - lambda E1) = (S + S^-1)/2 - lambda diag((1 - kappa^2/4)/(2 D^2))`, whose kernel contains `X^(1)` on a solution, and its inertia on the complement of `grad E1`: `(m - 1, N - m - 1, 1)` on the cn family with `0 < m < N/2`. |
| `axis(chain)` | The `ChainAxis` of a chain with these curvatures, closed or not. |
| `angular_velocity(chain)` | `F[n](w2[n] - lambda w1[n])` for the angular lifts of `X^(1)` and `X^(2)`; on a solution every row is `-s^2 V`. |

`ChainAxis` holds the axis `V = F[n] a[n](mu) / s` (`vector`) and the moment
`W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V` (`moment`), which do not
depend on `n` exactly on the recurrence (`residual` measures the deviation),
with

    <V, B[n]> = kappa[n],   s^2 |V|^2 = (lambda - 2c)^2 + 4 (J - 1),
    <W, V> = 2 (lambda - 2c).

It also holds a `point` of the axis line, the radius vectors `radii` from the
axis to the vertices, the `angles` `alpha[n]`, the `closing_angle` and the
number of `turns`.  On a critical ring `<V, A> = N` for the vector area `A`,
`V` is the height vector, `-V / (2N)` is the Lagrange multiplier of the
closing constraint, and `(W - c V, s V)` is the self-stress.

`quadratic_inertia(matrix)` returns the inertia `(positive, negative, zero)`
of a symmetric matrix.

### Holonomy and the closing defect

| API | Purpose |
| --- | --- |
| `twisted_holonomy`, `closing_defect` | The rotation `F[N](nu) H_sigma` of the chain with the same curvature and torsion angle `nu`, any real number, and the defect `D(nu) = 3 - tr Hol(nu) = 4 - sigma Delta_sigma(exp(i nu/2))^2`, conserved by every flow. |
| `closing_defect_derivatives`, `closing_order` | Taylor data of the defect at a torsion angle.  The order of vanishing is `0` without frame monodromy, `2` with it, and at least `4` exactly for closed rings, where `D''''/24` is the squared vector area. |
| `vector_area`, `vector_area_velocity` | Vector area `(1/2) sum gamma[n] x gamma[n+1]` of the centre line and its rate of change for given vertex velocities; the rate vanishes for the lifted velocities of every flow. |
| `holonomy_axis` | Axial vector of the twisted holonomy at a source angle `eta`, carried into the moving frames: `a[n+1] = L[n+1](eta)^T a[n]`, `a[n+N] = H_sigma a[n]`. |
| `closing_defect_gradient`, `closing_defect_field` | The gradient `2 a[n,3] / D[n]` of `D(eta)` and the generating flow `a[n,2] + kappa[n] a[n,1] / 2`, the Hamiltonian field of `-D(eta) / (4 sin eta)`.  The defects at different angles are in involution. |
| `generating_lax_vector`, `generating_lift` | Lax vectors of the generating flow of a transported sequence, with a simple pole at `cos(nu) = cos(eta)`, and the lift `(v[n], w[n])` of the flow of `D(eta)` at a torsion angle.  At `eta = 0` and `a[n] = (cos u[n], sin u[n], 0)` this is the sine–Gordon lift up to the factor `-2 (1 - cos mu)`. |

### The line complex of a critical ring

| API | Purpose |
| --- | --- |
| `kinematic_residuals` | Residuals of the two identities between consecutive tangents and binormals on which the criticality proof rests. |
| `height_vector` | Least-squares `V` with `<V, B[n]> = kappa[n]` and its residual, which vanishes exactly at torsion-critical rings. |
| `hinge_plucker_matrix`, `hinge_line_complex`, `LineComplex` | Plücker vectors `(B[n], gamma[n] x B[n])` of the hinge lines and their singular values: rank five (one linear line complex, one state of self-stress) at a critical ring, rank six otherwise. |
| `kirchhoff_constant`, `critical_wrench` | The values `W = 2 s T[n] + kappa[n] B[n+1] + s gamma[n] x V` and the self-stress `(W - c V, s V)`. |

### Elliptic families and the critical circles

The cn family `kappa[n] = A cn(omega + n delta; k)` with `delta = 2 K(k) m / N`,
`A = 2 k sn(delta) / dn(delta)` and `lambda = 2 cn(delta) / dn(delta)^2`
solves the recurrence with `sigma = (-1)^m`.  Its torsion cosine is the branch
`c_m(k) = cn(delta) + sn(delta)/dn(delta) Z(delta; k)`.

| API | Purpose |
| --- | --- |
| `elliptic_family(N, m, k)`, `EllipticFamily` | The family; `curvatures(phase)`, `configuration(phase)`, `stationary(phase)` (with the closed form `I = 4 k^2 (1 - k^2) (sn(delta)/dn(delta))^4`), `torsion_angle`, `phase_period`. |
| `EllipticFamily.closing_angle(phase)` | `Theta = -sum(alpha)` in closed form.  For `0 < m < N/2` it does not depend on the phase and decreases strictly from `0` to `-m pi` in the modulus; the family closes at `Theta = -2 pi j`, where `j` is the number of turns about the axis. |
| `closing_angle_curve`, `closing_moduli(N, m)` | `Theta` on a grid of moduli, and the roots `k_{N,m,j}` of `Theta = -2 pi j`, correct to about `1e-15` up to `N = 60`. |
| `torsion_limit_modulus(N, m, *, torsion_angle=0.0)` | A modulus with `c_m(k) = cos(torsion_angle)`; the default is the end of the admissible interval. |
| `closed_elliptic_family`, `principal_family`, `right_angle_family` | The closed families; `principal_family(N).torsion_angle` is the global minimum `mu_N` over anti-oriented rings. |
| `jacobi_zeta` | `Z(u; k)` by Carlson's symmetric forms. |

Modulo rotations, the regular closed torsion-critical rings with `N` hinges
are exactly the circles `Gamma_{m,j}` with `3 <= m <= N - 3` and
`1 <= j < min(m, N - m) / 2`; the monodromy sign is `(-1)^m`.

| API | Purpose |
| --- | --- |
| `critical_circles(N, *, sign=None)` | The complete list, ordered by `(m, j)`; empty for `N <= 5`.  For `N = 6` it is the classical Kaleidocycle `Gamma_{3,1}` alone, which is the whole anti-oriented configuration space. |
| `critical_circle(N, m, j)` | One circle: the cn family at the `j`-th closing modulus for `m < N/2`, the right-angle circle for `m = N/2`, and the mirror image of `Gamma_{N-m,j}` for `m > N/2`. |
| `CriticalCircle` | `winding`, `level`, `family`, `sign`, `torsion_angle`, `kind` (`"acute"`, `"right"`, `"obtuse"`), `inertia = (N - m - 3, m - 3, 1)`, `is_local_minimum` (`m = 3`), `is_local_maximum` (`m = N - 3`), `mirror`, and `configuration(phase)`, `stationary(phase)`. |
| `torsion_hessian`, `TorsionHessian` | The second variation of the torsion angle on the closed rings, with its inertia, Lagrange multipliers and stationarity residual. |
| `continuum_constants`, `branch_continuum_constants`, `planar_modulus`, `continuum_closing_density` | `k_inf` and `C_inf` of the continuum limit: `k_N = k_inf + O(N^-2)`, `mu_N = C_inf / N + O(N^-3)`. |

```python
from kaleidocycle.elliptic import critical_circles

for circle in critical_circles(11, sign=-1):
    stationary = circle.stationary(0.3)
    print(circle.winding, circle.level, circle.kind,
          circle.torsion_angle, circle.inertia, stationary.beta(3))
```

`EllipticFamily.axial_coordinates(phase, torsion_angle=...)` returns one row
of cylindrical coordinates `(R, theta, z)` per vertex, including the terminal
vertex, for `0 < m <= N/2`.  The azimuth is unwrapped.  Omitting the angle
gives the axial closure branch; set it to measure the height increment and
the rotation of an open screw orbit.

For `0 < m < N/2`, `family.edge_coplanarity_polynomial(d)` is the scalar
triple product of the directions of edges `0` and `d` (`2 <= d <= N - 2`) and
their displacement, multiplied by a positive denominator; its `coef` are the
constant, linear and quadratic coefficients in
`X = sn^2(u + (d+1) delta/2; k)`.  `family.coplanar_edge_phases(d)` returns
the candidate phases in `[0, 2K)`; at a candidate the finite segments can
still be disjoint.  For the eleven-hinge `T(2, 5)` family the edges `0` and
`3` are coplanar near `X = 0.721123`, at two phases.  These routines use
double precision; the Jacobi manuscript gives rational root enclosures for
its finite torus-knot examples.

`python scripts/verify_critical_circles.py` checks closure, criticality, the
Hessian inertia, the axial winding, `<V, A> = N` and `X^(j) = beta[j] X^(1)`
on every circle for a range of `N`, and repeats the random search behind the
six-hinge theorem.

### Explicit rings

| API | Ring |
| --- | --- |
| `torus_knot_binormals(cells, turns)` | Oriented, `N = 3 cells`, centre line the `(turns, cells)` torus knot, self-linking `cells * turns`; its mirror image `B[n] -> (-1)^n B[n]` has self-linking `3 cells / 2 - cells * turns`. |
| `nine_hinge_binormals(*, sign)` | The reflection-symmetric nine-hinge unknots: `cos mu = 1/2` and two half-twists (`sign=1`), `cos mu = -3/4` and one half-twist (`sign=-1`). |
| `acute_eleven_binormals()` | Anti-oriented, `cos mu = 7/25`, one curvature sign change per twisted period. |
