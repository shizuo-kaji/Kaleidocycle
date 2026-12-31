[English](README.md) | [日本語](README.ja.md)

# Kaleidocycle Python Toolkit

`kaleidocycle` is the Python package of the
[Kaleidocycle repository](../README.md). It ports the Maple, Mathematica and
MATLAB code to Python and implements the constructions of the accompanying
papers: numerical search, explicit theta-function and elliptic solutions,
integrable deformations, rigidity analysis, 3D-printable CAD models and the
browser-based [Kaleidocycle Studio](#kaleidocycle-studio).

A kaleidocycle with `N` hinges is stored as its binormals `B[0], ..., B[N]`,
the unit hinge directions in `R^3`, an array of shape `(N + 1, 3)`. Adjacent
binormals meet at a constant torsion angle `mu`, and the last one is
`B[N] = sign * B[0]`: `sign = 1` for an *oriented* ring and `sign = -1` for an
*anti-oriented* one, which has the topology of a Möbius band. The package uses
the notation of the papers throughout: Cayley curvatures `kappa = 2 tan(phi/2)`
of the bending angles `phi`, flows `X^(j)` indexed by a non-zero integer `j`,
and critical circles `Gamma_{m,j}`.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Notebooks](#notebooks)
- [Kaleidocycle Studio](#kaleidocycle-studio)
  - [3D print](#3d-print)
- [Shared samples](#shared-samples)
- [Package layout](#package-layout)
- [The `Kaleidocycle` class](#the-kaleidocycle-class)
- [Exact constructions](#exact-constructions)
  - [Theta functions](#theta-functions)
  - [Elliptic critical families](#elliptic-critical-families)
  - [Right-angle circles and torus knots](#right-angle-circles-and-torus-knots)
- [Integrable deformations](#integrable-deformations)
- [Analysis](#analysis)
  - [Reports and critical points](#reports-and-critical-points)
  - [Mobility](#mobility)
  - [Motions](#motions)
- [3D-printable CAD models](#3d-printable-cad-models)
  - [Hinge types](#hinge-types)
  - [Contact checks](#contact-checks)
- [Development](#development)
- [Further documentation](#further-documentation)
- [References](#references)

## Install

Python 3.11 or later is required. From this directory:

```bash
python -m pip install -e ".[dev]"
```

or, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Quote the extras so that zsh does not treat the brackets as a glob.

| Extra | Adds |
| --- | --- |
| `dev` | pytest, Ruff, and JupyterLab with ipywidgets and ipympl |
| `cad` | build123d, for the [3D-printable CAD models](#3d-printable-cad-models) |

Run the test suite with `pytest`; see [Development](#development).

## Quick start

```python
import numpy as np

from kaleidocycle import Kaleidocycle, critical_circle

# The anti-oriented ring of minimum torsion with seven hinges.
kc = Kaleidocycle.minimise(7, sign=-1, seed=42)
print(kc.torsion_angle, kc.self_linking)  # 1.2709... (mu_7) and 1.5
print(kc.report())                        # invariants, Hamiltonians, residuals
kc.plot()

# The same ring exactly: a point of the principal critical circle Gamma_{3,1}.
exact = Kaleidocycle(critical_circle(7, 3, 1).configuration(0.3).binormals, -1)

# Its motion along the first mKdV flow X^(1), and a built-in sample saved as JSON.
motion = exact.flow(1, np.linspace(0.0, 5.0, 101))
Kaleidocycle.sample("classic_k6_right_angle").save("classic_k6.json")
```

In a notebook, `%matplotlib widget` makes the 3D plots rotatable.

## Notebooks

Interactive examples live in [`notebooks/`](notebooks/). Use
`%matplotlib widget` for 3D interaction and make sure the notebook kernel uses
the project environment.

| Notebook | Contents |
| --- | --- |
| [`FindKaleidocycles`](notebooks/FindKaleidocycles.ipynb) | Minimisation, multi-seed search and critical points under the constraints. |
| [`ExplicitConstructionWithTheta`](notebooks/ExplicitConstructionWithTheta.ipynb) | The historical theta-function construction, compared with the critical circles. |
| [`AlternatingTwistedK6`](notebooks/AlternatingTwistedK6.ipynb) | K6 rings built from twisted paper links whose consecutive edge cosines alternate between `−cos α` and `cos α`, constructed explicitly and solved numerically, with a check of their threefold symmetry. |
| [`IntegrableDeformations`](notebooks/IntegrableDeformations.ipynb) | The positive mKdV hierarchy, its spectral Hamiltonians and lifts, the anti-periodic sine–Gordon flow, and numerical conservation. |
| [`IntegrableTheorems`](notebooks/IntegrableTheorems.ipynb) | Interactive tour of Theorems A–D of *Integrable deformations of Kaleidocycles*: dimension counts and rank loss, commuting flows, the QRT curve and the constants of the proportional flows, the torsion index and the complete list of critical circles, the global minimum, nearby fibres and the six-hinge circle, and the continuum limit. |
| [`SelfCrossing`](notebooks/SelfCrossing.ipynb) | Certifies a K12 self-crossing under the first mKdV flow, with static diagnostics and an interactive 3D time slider. |
| [`LocalDoF`](notebooks/LocalDoF.ipynb) | Mobility, self-stresses and their stress forms, and finite motions traced by continuation. |
| [`Animation`](notebooks/Animation.ipynb) | Motions along the flows: frames, invariants, aligned vertex paths, animations and the space–time picture of the curvatures. |
| [`CADModelGeneration`](notebooks/CADModelGeneration.ipynb) | Parametric 3D-printable twisted-plate CAD export (`.stl`, `.step`, `.3mf`) with optional `build123d`. A parameter cell chooses the ring (`N`, sign, a minimiser, a critical circle or a sample) and the print geometry. |

## Kaleidocycle Studio

Run `python -m kaleidocycle.web` after installation to open the bundled
Studio. The examples, mathematical comments and JSON export work offline.
Studio opens on the minimum-torsion anti-oriented K9 in **Twisted ribbon** view. Both the positive mKdV and negative sine–Gordon flows are available.
**Browse examples** and **Model lab** open the same chooser. Use **Customise**
on a supported example to preview parameter changes, then **Generate model**
to load the result. **Motion → Interactive geometry** groups vertex dragging,
torsion, phase on a critical circle, mirror duality and the start pose.
**Set as start** assigns the current pose to `t = 0`. **Return to start**
restores that pose. **Restore previous start** changes the time origin back
without moving the ring. **Undo** and **Redo** keep up to 48 edits. The 3D
viewport keeps playback, flow and speed controls available across tabs.

Try **Browse examples → Guided examples** for four short investigations.
Select a vertex in 3D, **Curvature** or **Phase plane**. **Pin A** keeps
a comparison pose and **Trace** lets you revisit sampled configurations,
compare flows and save CSV. Use `F` to present and ⇩ to save figures or
record clips. **Share** (⧉) distinguishes a model link, a Python-compatible
pose and a Studio scene. If the link would open the original model after
an edit, use **Save current pose** to keep the edited shape. **Save scene**
also keeps the start pose, camera and analysis view. Save traces separately.

Open **Configuration space** in the 3D viewport to follow the current pose
during **Run flow**. Click the diagram to pause at a chosen configuration
with the same torsion, or focus the diagram and move with the arrow keys.
**Mobility** shows the degrees of freedom at fixed torsion and **Flow directions**
counts the independent directions of X(1) and X(2) at that pose. Open the
two-component K7 or the near-minimum K8 torus from **Browse examples**.
The K7 diagram shows a circle for each component. On the K8 torus,
opposite sides of the diagram meet.

**Flow X(j)** chooses the flow by its index, as in the Python package: the
mKdV hierarchy `X(1), …, X(N)` and, on anti-oriented rings such as
`generic_k8_nonoriented`, the negative hierarchy `X(−1), …, X(−N)`, where
`X(−1)` is the semi-discrete sine–Gordon flow. Critical circles are named
`Γ(N, m, j)` with `3 ≤ m ≤ N − 3`, as in `critical_circle(N, m, j)`, and their
phase is measured in turns.

**[Open Kaleidocycle Studio](https://shizuo-kaji.github.io/Kaleidocycle/)**

[`web/`](web/) contains a three.js studio for the integrable hierarchy and
constrained editing of closed constant-torsion kaleidocycles. Its Model lab
builds exact elliptic critical circles, right-angle circles and torus-knot
rings in the browser. The lower-left **Analysis** button opens the same
workspace and settings as the sidebar tab, with **Motion** controls available
alongside it. **Overview** plots the curvature profile, the QRT phase plane,
the closing angle Θ(k) and the closing defect D(ν), a curve that no flow
changes. The closing plot follows the current elliptic
branch. Select **Model lab preview** to examine another branch. Point at a
curvature bar or tap it to highlight its vertex and compare the value with
the start. Choose among seven analysis tools in the sidebar, or use the
**Analysis view** menu on small screens and in the viewport.
**Critical circles** charts the complete list of
torsion-critical circles and loads any of them with a click, and
**Commuting flows** tabulates the constants β(j) with X(j) = β(j) X(1) on a
critical ring. **Theory notes**
reveals the mathematical background.

### 3D print

**3D print** works with the model currently displayed in Studio. **Browse
examples → 3D print** offers nine builds sliced for a Bambu Lab P2S,
including K20 and K24 outside the principal family. These examples load
their own dimensions (16.8 mm hinges and 0.40 mm clearance). Use **Defaults**
to apply the starting dimensions to the current model.

Press **Enter** or leave a number field to apply a change. **Esc** restores
the previous value. The preview stays in place while you type.

**FDM** uses a Bambu Lab P2S, PLA Basic, a 0.4 mm
nozzle and 0.20 mm layers as the reference setup. **Ribbon** follows the
centreline with thin twisted links and short captive hinges. Each hinge
is supported at both ends. Shallow axes use two opposing cones. Steep
axes use a 6.12 mm through-pin with a narrow lower arm that leaves room
to remove support from either side of the sleeve. **Open frame**,
**Diamonds** and **Captive ring** use the same hinges. Each gold ring in the
preview is a loose part printed around a central rail. Its 0.70 mm radial
gap is independent of **Joint clearance**. Collision checks include each
ring sliding from stop to stop along its rail, without tilt or sideways
play. Check the slots for trapped support on a test print. Set **Edge
length** and **Hinge length** independently. The latter is the full ribbon
width along a hinge (15–60 mm, default 20 mm). Longer hinges reduce rocking.
**Fits 1 plate** checks the ring in the export pose, excluding supports and
brim. **Joint clearance** starts at 0.35 mm. For a loose joint, try reducing
it by 0.05 mm on a sample. If it binds after cleaning, increase it by 0.05 mm.
Use removable supports from the build plate only. **Support-free** starts
at 0.40 mm clearance and keeps the integral feet and arches for spatial rings.
**Optimise phase** searches the active critical
circle and checks the gaps through a sampled cycle. Clear it to keep the
current shape. General and edited models use the current pose and check
clearance in that pose alone. Start with **Test joints · 3MF**.
Expand the support settings under **Link design** for slicer guidance
specific to the model and dimensions. For the K7 Ribbon with 20 mm hinges
and 0.35 mm clearance, use a 0.10 mm initial layer on the joint sample
and 0.20 mm on the full ring. The 3MF stores geometry and placement. Choose the
printer and configure supports in the slicer. The FDM designs are prototypes.
They have been sliced but have yet to be printed.

The same selector offers **SLS** for powder-bed assemblies and **Pins**
or **Snap-in** for separate parts. Large sets can be exported one numbered
plate at a time. These three options share the solid, open-frame, diamond
and captive-ring link designs. In SLS mode, **Joint test · 3MF** exports two
linked parts for a physical trial. The complete assembly is checked for
clearance in the export pose. Use **Check contacts** separately to sample
the motion.

### Running Studio from source

When served over HTTP, the built-in menu reads the same canonical JSON files in
`data/kaleidocycles/` that notebooks load through `load_sample()`.

To run it locally:

```bash
python -m http.server 8000   # from this directory
```

then open <http://localhost:8000/web/>. Directly opening `web/index.html` also
works, using a generated static fallback because browsers do not permit a
`file://` page to fetch neighbouring JSON files.

Select **Self-crossing K12 · first mKdV flow** in the studio's built-in menu
for the pre-contact counterexample (`counterexample_k12_self_crossing`). Its
certified decimal inputs are in
[`data/counterexamples/`](data/counterexamples/README.md), with the
certificate and interactive diagnostics in `notebooks/SelfCrossing.ipynb`.
Rebuild the shared sample and offline fallback with
`python scripts/build_self_crossing.py`.

## Shared samples

Named configurations live in `data/kaleidocycles/`, the single catalogue read
by both the notebooks and the studio. `Kaleidocycle.sample(name)` (or `load_sample(name)`)
reads one, `sample_catalogue()` returns the catalogue, and `export_sample()`
promotes a notebook result into it:

```python
from kaleidocycle import Kaleidocycle, export_sample

# Promote a notebook result to the canonical built-in catalogue.
ring = Kaleidocycle.random(
    15,
    sign=-1,
    seed=3,
    name="my_named_sample",
    comment=r"The anti-periodic hinges obey $B_{n+15}=-B_n$.",
    metadata={"kind": "generic", "non_critical": True},
)
export_sample(ring)
```

Use `ring.comment` to read a sample's notes. The top-level JSON `comment`
field round-trips through `Kaleidocycle.load()` and `save()` (`import_json()`
and `export_json()`). Studio renders equations between `$…$` or `$$…$$` even
offline. Choose **Edit example comment** to change the notes and
**Save pose** to save them.

`save()` writes `Kaleidocycle.name` as the top-level `name`, or the file name
when the ring has none. After adding
or changing canonical samples, run `python scripts/build_web_samples.py` to
refresh `catalog.json` and the generated fallback used only in direct-file
mode. The featured exact samples are regenerated by
`python scripts/build_featured_samples.py`; see
[Right-angle circles and torus knots](#right-angle-circles-and-torus-knots).

## Package layout

All modules live in `src/kaleidocycle/`; every public name is also available
from the package root. The integrable-deformation functions are tabulated in
the [API reference](api.md).

- [`constraints.py`](src/kaleidocycle/constraints.py): the `2N + 3` quadratic
  equations of a closed ring (unit binormals, constant torsion, closure), their
  exact Jacobian and constant Hessian, Gauss–Newton projection and random
  closed rings. Every other module uses this one constraint map.
- [`geometry.py`](src/kaleidocycle/geometry.py): the `Kaleidocycle` class, and
  conversions between binormals, tangents and vertices, twist, writhe and
  self-linking.
- [`integrable.py`](src/kaleidocycle/integrable.py): curvature coordinates,
  discrete Frenet reconstruction, the hierarchy fields `X^(j)` (positive mKdV
  and, for `sign = -1`, negative with `X^(-1)` sine–Gordon), compatible lifts,
  twisted-Floquet Hamiltonians, the Poisson operator and time integration.
- [`stationary.py`](src/kaleidocycle/stationary.py): `Stationary`, the
  stationary recurrence `D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n]` in
  one object: its residual and invariants, Lax vector, the constants `beta[j]`
  of the proportional flows, the axis and axial angles of a chain, and the
  Jacobi operator.
- [`elliptic.py`](src/kaleidocycle/elliptic.py): Jacobi elliptic
  torsion-critical families `kappa_n = A cn(omega + n delta; k)`, closing
  moduli, the principal family and minimum torsion `mu_N`, right-angle
  circles, the complete list of critical circles `Gamma_{m,j}`, the torsion
  Hessian (index theorem) and continuum constants.
- [`holonomy.py`](src/kaleidocycle/holonomy.py): closure as a spectral
  condition: the twisted holonomy, the closing defect and its order of
  vanishing, the vector area, and the generating flows of the holonomy axis.
- [`line_complex.py`](src/kaleidocycle/line_complex.py): the height vector of
  a critical ring, the linear line complex of its hinge lines and the
  self-stress.
- [`examples.py`](src/kaleidocycle/examples.py): explicit rings: torus-knot
  rings and the reflection-symmetric nine- and eleven-hinge examples.
- [`solvers.py`](src/kaleidocycle/solvers.py): `minimise`, multi-seed
  `search`, stationarity and `critical_point` (Newton's method on the Lagrange
  system, which also reaches saddles).
- [`rigidity.py`](src/kaleidocycle/rigidity.py): `mobility` (motions,
  self-stresses and their stress forms) and `follow`, a predictor–corrector
  continuation of finite motions.
- [`animation.py`](src/kaleidocycle/animation.py): `Motion`, a sequence of
  rings with its times, invariants, alignment and animation.
- [`visualization.py`](src/kaleidocycle/visualization.py): one `plot` for
  rings and motions (band, tetrahedra, centre line, binormals), `animate` and
  the unfolded `paper_model`.
- [`theta.py`](src/kaleidocycle/theta.py): the historical theta-function
  construction (a submodule only; the critical circles are exact).
- [`transform.py`](src/kaleidocycle/transform.py): the mirror duality and
  reversal.
- [`collisions.py`](src/kaleidocycle/collisions.py),
  [`collision_certificate.py`](src/kaleidocycle/collision_certificate.py) and
  [`collision_visualization.py`](src/kaleidocycle/collision_visualization.py):
  the K12 self-crossing under the first mKdV flow, its interval certificate
  and figures.
- [`cad.py`](src/kaleidocycle/cad.py): optional `build123d`-based parametric 3D
  CAD generator for print-in-place twisted-plate links and assemblies;
  [`cad_check.py`](src/kaleidocycle/cad_check.py) checks the parts for
  contacts.
- [`io.py`](src/kaleidocycle/io.py), [`samples.py`](src/kaleidocycle/samples.py)
  and [`report.py`](src/kaleidocycle/report.py): JSON and CSV files, the shared
  sample catalogue, and the text report.

## The `Kaleidocycle` class

A `Kaleidocycle` is an immutable closed ring: construction checks closure,
constant torsion and regularity (no parallel binormals and no cusps), and
`Constraints(sign).project` moves nearby data onto the closed rings.

| Constructor | Ring |
| --- | --- |
| `Kaleidocycle(binormals, sign)` | From an `(N + 1, 3)` array; `from_binormals` infers the sign. |
| `from_vertices(vertices)`, `from_curvatures(kappa, mu, sign=)` | From the centre line, or from curvatures and torsion angle. |
| `random(n, sign=, torsion_angle=None, half_twists=None, seed=None)` | A generic ring, projected from a perturbed twisted circle. |
| `minimise(n, sign=, objective=None, maximise=False, seed=None, ...)` | A minimiser of the torsion angle (default) or of `E1`. |
| `sample(name)`, `load(path)` | A built-in sample, or a JSON file. |

| Property | Meaning |
| --- | --- |
| `n`, `sign`, `binormals` | Number of hinges, monodromy sign, binormals `(N + 1, 3)`. |
| `tangents`, `normals`, `vertices` | The frame and the centre line (`vertices[0] = 0`, unit edges). |
| `curvatures`, `angles`, `torsion_angle` | `kappa`, the bending angles `phi` and `mu`. |
| `twist`, `writhe`, `self_linking` | `Tw = N mu / (2 pi)`, the Gauss writhe `Wr`, and `SL = Tw + Wr`. |
| `stationary` | The curvatures as a `Stationary` sequence with its least-squares multiplier. |
| `constraints`, `framed_polygon` | The constraint map and the reconstructed frames. |

`SL = 3/2` on the principal family, and `2 SL` counts the half-twists of the
strip. The methods are `flow(j, times)` (a `Motion`), `mobility()`, `report()`,
`plot()`, `save(path)` and `with_binormals()`.

## Exact constructions

### Theta functions

`kaleidocycle.theta` keeps the theta-function construction of the first paper
in its historical parametrisation, evaluated in `mpmath` with exact theta
derivatives. Its rings are the critical circles of the next section:

```python
from kaleidocycle.theta import solve_closure_conditions, theta_binormals

v, r, y = solve_closure_conditions(7, 3)
binormals = theta_binormals(v, 0.0, r, y, 7)  # a ring of Gamma_{3,1}
```

### Elliptic critical families

The torsion-critical configurations are Jacobi elliptic families with an
integer winding `m`. They close at explicit moduli, and the principal family
`m = 3` realises the global minimum `mu_N` of the torsion angle of
anti-oriented rings:

```python
from kaleidocycle import (
    continuum_constants,
    critical_circle,
    principal_family,
    torsion_hessian,
)

family = principal_family(9)          # m = 3, closing modulus k_9
print(family.torsion_angle)           # mu_9 = 0.945665469...
ring = family.configuration(0.3)      # closed anti-oriented ring, 10 binormals

# Index theorem: Hess(mu) modulo rotations has inertia (N-m-3, m-3, 1).
for level in (1, 2):
    saddle = critical_circle(13, 5, level)
    binormals = saddle.configuration().binormals
    print(torsion_hessian(binormals, sign=saddle.sign).inertia)

print(continuum_constants())          # (k_inf, C_inf) = (0.63092..., 8.09349...)
```

These families account for every regular critical point. For `N >= 7` the
regular closed torsion-critical configurations form exactly the circles
`Gamma_{m,j}` with `3 <= m <= N - 3` and `1 <= j < min(m, N - m) / 2`, of
monodromy sign `(-1)^m`; `Gamma_{3,1}` is the only regular local minimum
and its mirror image `Gamma_{N-3,1}` the only regular local maximum.
`critical_circles(N)` returns the list:

```python
from kaleidocycle import critical_circle, critical_circles

for circle in critical_circles(11, sign=-1):
    # m, j, acute/right/obtuse, torsion angle, Hessian inertia (N-m-3, m-3, 1)
    print(circle.winding, circle.level, circle.kind,
          circle.torsion_angle, circle.inertia)

# On a critical ring every flow is a multiple of the first mKdV flow:
# X^(j) = beta[j] X^(1), with generating function
# (1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2).
print(critical_circle(11, 4, 1).stationary(0.3).beta(4))
```

With six hinges the list is the classical Kaleidocycle `Gamma_{3,1}` alone,
and it is the whole anti-oriented configuration space: six links close in
the anti-oriented way only at the right angle, and in the oriented way only
with a fold. `python scripts/verify_critical_circles.py` checks the list and
repeats the random search that illustrates the six-hinge statement.

### Right-angle circles and torus knots

The right-angle critical circle is `Gamma_{N/2,j}` (`c = 0`,
`kappa[n+2] = -kappa[n]`, `k = sin(2 pi j / N)`); `critical_circle(6, 3, 1)` is
the classical hexagonal Kaleidocycle. `examples.torus_knot_binormals(cells, turns)`
is the explicit oriented ring with `N = 3 * cells` hinges whose centre line is
the `(turns, cells)` torus knot and whose self-linking `cells * turns` grows
quadratically in `N`. The mirror duality `transform.mirror`,
`B[n] -> (-1)^n B[n]`, replaces `mu` by `pi - mu`, the sign by `(-1)^N sign` and
`SL` by `N/2 - SL`, and exchanges `Gamma_{m,j}` and `Gamma_{N-m,j}`.

```python
from kaleidocycle import Kaleidocycle, critical_circle, mirror, torus_knot_binormals

k6 = critical_circle(6, 3, 1)         # the classical hexagonal Kaleidocycle
print(k6.torsion_angle)               # pi / 2
knot = Kaleidocycle(torus_knot_binormals(5, 2), 1)  # SL = 10
print(mirror(knot).self_linking)      # 15/2 - 10 = -5/2
```

`python scripts/build_featured_samples.py` regenerates the featured built-in
samples from these functions (classical K6, principal K7 and K48, elliptic
saddles and torus knots, right-angle energy minima and the K15 with
`SL = 10`). It validates closure, constant torsion and self-linking before
exporting them.

## Integrable deformations

```python
import numpy as np

from kaleidocycle import Kaleidocycle

kc = Kaleidocycle.sample("generic_k8_nonoriented")
motion = kc.flow(-1, np.linspace(0.0, 1.0, 101))  # sine-Gordon, sign = -1 only

print(motion.residuals.max())                     # closure along the motion
print(np.ptp(motion.hamiltonians(3), axis=0))     # E1, E2, E3 are conserved
motion.aligned().plot()                           # vertex paths modulo rotations
```

The flows are indexed by a non-zero integer `j`: `j >= 1` is the `j`-th flow
`X^(j)` of the positive mKdV hierarchy, for both signs, and `j <= -1` the
negative hierarchy of an anti-oriented ring, with `X^(-1)` the semi-discrete
sine–Gordon flow. `integrate_curvature_flow` integrates the curvatures alone
and `hierarchy_field(kappa, j, sign=)` is the velocity field. The complete
interface is described in the
[integrable deformation API](api.md#integrable-deformation-api).

## Analysis

`principal_family(9).axial_coordinates(phase=0.3)` returns one period of
vertices in cylindrical coordinates, including the terminal vertex. Each row
contains the radius, unwrapped azimuth and height. Pass `torsion_angle=` to
evaluate a different screw motion of the same curvature profile.

### Reports and critical points

`kc.report()` summarises the ring: its invariants, the Hamiltonians `E1` and
`E2`, the twist, writhe and self-linking, the stationary recurrence and the
closure residual. A ring is torsion-critical exactly when `kc.stationary`
solves the recurrence, with `kc.stationary.torsion_angle` its torsion angle.
`solvers.stationarity` measures the constrained gradient of an objective, and
`critical_point` finds the nearby critical point by Newton's method on the
Lagrange system, so that it also reaches saddles:

```python
from kaleidocycle import Kaleidocycle, critical_point, search

kc = Kaleidocycle.sample("principal_k9_minimum")
print(kc.report())

# Distinct minima of the torsion angle from several starts, best first.
for result in search(7, sign=-1, seeds=range(6)):
    print(result.value, result.kaleidocycle.metadata["seeds"])

saddle = critical_point(Kaleidocycle.random(9, sign=-1, seed=0).binormals, sign=-1)
```

### Mobility

`kc.mobility()` counts the motions that preserve the constraints, modulo
rotations: `N - 5` for a regular ring with free torsion, and
`kc.mobility(fixed_torsion=True)` gives `N - 6`, or `N - 5` at a
torsion-critical ring. There a self-stress appears; `stress_forms()` restricts
the constant Hessian of the stressed constraints to the motions, a positive
multiple of `Hess(mu)` with inertia `(N - m - 3, m - 3, 1)` on `Gamma_{m,j}`.
`follow` traces a finite motion by predictor–corrector continuation:

```python
from kaleidocycle import Kaleidocycle, follow, quadratic_inertia

kc = Kaleidocycle.sample("principal_k9_minimum")
fixed = kc.mobility(fixed_torsion=True)
print(fixed.degrees_of_freedom, fixed.self_stresses)        # 4 1
print([quadratic_inertia(form) for form in fixed.stress_forms()])  # [(3, 0, 1)]

path = follow(kc.binormals, fixed.motions[:, 0], sign=-1,
              torsion_angle=kc.torsion_angle, steps=20)
```

See [`notebooks/LocalDoF.ipynb`](notebooks/LocalDoF.ipynb) for a worked
example.

### Motions

`Motion` holds the binormals of its frames, `(frames, N + 1, 3)`, with the
times and the flow that produced it. Indexing gives the frames as
`Kaleidocycle` objects; `vertices`, `curvatures`, `torsion_angles`,
`residuals` and `hamiltonians(count)` evaluate every frame, `aligned()`
removes the rotations by a Kabsch fit of the centre lines, and `plot`,
`animate` and `save(path)` draw it. `Motion.from_rings` collects any rings,
for example the phases of a critical circle.

## 3D-printable CAD models

Parametric 3D CAD export (`.stl`, `.step`, `.3mf`) for twisted-plate links
uses `build123d` as an optional extra:

```bash
python -m pip install -e ".[cad]"
```

If `build123d` is already installed in your conda environment, no extra install
is needed. In Studio, **Pins / Snap-in → Clearances & gaps (mm)** controls the
knuckle and plate-edge gaps, the holding and turning clearances of pin hinges,
the snap gap of cone hinges and the space around the optional captive ring.
The preview and STL/3MF exports use these dimensions. **Warn below (mm)**
sets the distance flagged by **Check contacts** (default 0.4 mm). When a pair
falls below this limit, the viewport shows the closest measured pose, labels
the two links and displays their gap in millimetres. STEP export
uses the Python package. See [3D print](#3d-print) for the Studio workflow.

```python
from kaleidocycle import (
    Kaleidocycle,
    check_kaleidocycle_clearance,
    export_kaleidocycle,
    export_twisted_plate,
)

# Export a single link with custom torsion angle, ribbon width, and edge length
export_twisted_plate(
    "unit.stl",
    torsion_angle=72.8,
    ribbon_width=43.0,
    edge_length=29.0,
    degrees=True,
    with_ring=False,  # set True to include the captive print-in-place ring
)

# The links of a kaleidocycle: a .3mf file arranges all N units on one plate
kc = Kaleidocycle.sample("principal_k7_minimum")
export_kaleidocycle(kc, "k7_plate.3mf", ribbon_width=43.0, edge_length=29.0, with_ring=True)
export_kaleidocycle(kc, "k7_plate_cone.3mf", hinge_type="cone")  # snap-in hinges
export_kaleidocycle(kc, "k7_assembly.step", assembly=True)

# Contact check through a full rotation (also run by every export above)
print(check_kaleidocycle_clearance(kc, ribbon_width=43.0, edge_length=29.0).summary())
```

`.3mf` output is a plain 3MF (core specification) without slicer project
settings, so Bambu Studio, OrcaSlicer, and PrusaSlicer open it as geometry and
keep the printer, filament, and process presets currently selected. Each unit
is one object (with `plate` and `ring` parts when `with_ring=True`), resting on
the bed and laid out around `bed_center=(128, 128)` (the centre of a 256 mm
bed; pass another value for smaller printers). Bambu Studio 02.08.02 shows a
"3mf file has invalid config, load geometry data only" notice for any 3MF
without Bambu project settings; this was fixed in 02.08.04, and the geometry
loads either way.

### Hinge types

Two hinge types (`hinge_type`) reproduce NovemberKou's printed designs:

- `"pin"` (default, "Material-saving Design"): adjacent links are joined by
  octagonal hinge pins (`build_hinge_pin`). Print plates include one pin per
  unit (object `hinge_pin`, lying flat; pass `with_pins=False` to omit them),
  and assemblies show the pins in place. The pin is 4 mm corner to corner
  (`pin_diameter`) with a hollow 1.8 mm core and 0.5 mm end chamfers. The
  bottom knuckles hold it in 4.18 mm bores (`pin_fit_clearance=0.09` at the
  corners); FDM printers make horizontal holes slightly undersized, so this
  is a snug push fit. The top knuckles of the neighbouring link turn on it in
  4.6 mm bores (`pin_clearance=0.3`). Knuckles are 7 mm in diameter with
  0.4 mm axial gaps (`hinge_gap`), and the plate edge bridged over the mating
  knuckles stays 0.4 mm clear of them (`gap`). The bores have a flat teardrop
  top 0.3 mm above the bore, so that they print without support and the
  bridged top can sag without touching the pin. These clearances are wider
  than the reference design's (4.0 mm and 4.4 mm bores, 0.2 mm gaps): in a
  test print its pin did not go in and its knuckles turned stiffly. If the pin
  still does not go in, raise `pin_fit_clearance` slightly; if it slides out,
  lower it (in test prints 0.07 mm was too tight and 0.1 mm too loose). If the hinge turns stiffly, raise `pin_clearance`,
  `hinge_gap` or `gap`.
- `"cone"` ("Twisted Plate with Ring"): no separate parts. The two outer
  bottom knuckles carry 60-degree cones with a 4 mm base (`cone_diameter`,
  `cone_angle`) that snap into matching sockets in the outer ends of the
  neighbour's top knuckles, with 0.2 mm axial play (0.17 mm normal to the
  cone). Knuckles are 6 mm in diameter; each socketed knuckle keeps a 2.25 mm
  gap (`snap_gap`) on its inner side so that it can flex past the cone tip
  (about 0.95 mm) during assembly.

The plates are 2.4 mm thick by default (`body_thickness`, six lines of a
0.4 mm nozzle), which prints more reliably than thinner plates. The default
ribbon is 43 mm wide: for the principal K7 above with
29 mm edges, links two apart touch each other near the centre of the ring at
44-45 mm, while 43 mm keeps them at least 0.66 mm apart through the whole
rotation. Thicker plates reduce this margin, which every export checks.

### Contact checks

Every export checks the parts for contacts first (`kaleidocycle.cad_check`).
`check_hinge_fit` joins a link to a copy of itself and requires the knuckles,
pins, cones and sockets to stay apart; a pin may touch the knuckles that hold
it, but not cut into them.
For a kaleidocycle, `check_kaleidocycle_clearance` also traces one full
rotation with the first mKdV flow `X^(1)` and measures every pair
of links: links that do not share a hinge must stay `min_clearance` (0.4 mm)
apart, and adjacent links must not touch away from their hinge. Contacts raise
a `ClearanceWarning` (or `ClearanceError` with `check_clearance="error"`);
`check_clearance=False` skips the check. The captive ring is checked at its
printed position.

## Development

- `pytest` runs the suite. Tests that need build123d are marked `cad`;
  deselect them with `pytest -m "not cad"`.
- `ruff format` and `ruff check` keep the code to PEP 8 with 88-character
  lines.
- `node web/test_sim.js` checks the studio's mathematics against the Python
  package, and `node web/test_print.js` its 3D-print links against build123d.
  The other `web/test_*.js` files check the analysis tools; among them
  `test_stationary.js` covers the closing angle, the list of critical
  circles, the flow constants and the closing defect.

| Script | Purpose |
| --- | --- |
| [`build_web_samples.py`](scripts/build_web_samples.py) | Rebuild `catalog.json` and `web/sample-fallback.js` after changing `data/kaleidocycles/`. |
| [`build_featured_samples.py`](scripts/build_featured_samples.py) | Regenerate the exact featured samples and the fallback. |
| [`build_self_crossing.py`](scripts/build_self_crossing.py) | Rebuild the self-crossing sample from `data/counterexamples/`. |
| [`verify_critical_circles.py`](scripts/verify_critical_circles.py) | Check closure, criticality, Hessian inertia, axial winding and `<V, A> = N` on every critical circle for a range of `N`, and search at random for closed six-hinge rings. |
| [`vendor_manifold.py`](scripts/vendor_manifold.py) | Repackage the npm package manifold-3d as `web/vendor/manifold-classic.js` for the studio's 3D print card. |

## Further documentation

- [Repository overview](../README.md): background, papers, patent and the
  physical models.
- [API reference](api.md): the integrable-deformation API.
- [Kaleidocycle Studio](#kaleidocycle-studio) covers the browser controls,
  analysis tools and print settings.
- [Self-crossing certificate](data/counterexamples/README.md): the data format
  of the certified K12 self-crossing.

## References

- Shizuo Kaji, Kenji Kajiwara, Shota Shigetomi,
  [*An explicit construction of Kaleidocycles by elliptic theta functions*](https://doi.org/10.1111/sapm.70224),
  Studies in Applied Mathematics 156(5) (2026), e70224,
  [arXiv:2308.04977](https://arxiv.org/abs/2308.04977): the theta-function
  construction in `theta.py`.
- Shizuo Kaji, Kenji Kajiwara, Hyeongki Park,
  [*Linkage Mechanisms Governed by Integrable Deformations of Discrete Space Curves*](https://arxiv.org/abs/1903.06360),
  in *Nonlinear Systems and Their Remarkable Mathematical Structures*, Vol. 2,
  CRC Press, 2019: the semi-discrete mKdV and sine–Gordon motions.
- *Integrable deformations of Kaleidocycles* (manuscript): the hierarchy,
  elliptic families and theorems behind `integrable.py`, `holonomy.py`,
  `line_complex.py`, `stationary.py`, `elliptic.py` and
  `IntegrableTheorems.ipynb`.

See the [repository README](../README.md#references--further-reading) for the
full list of papers and articles.
