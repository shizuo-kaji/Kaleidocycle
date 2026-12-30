# Kaleidocycle Studio

**[Open the hosted studio](https://shizuo-kaji.github.io/Kaleidocycle/)**

Kaleidocycle Studio is a local, interactive laboratory for closed,
constant-torsion kaleidocycles. It reconstructs the ring from Cayley curvature
coordinates, evolves it with the integrable hierarchy and keeps direct edits on
the closed-configuration locus.

Studio opens on the minimum-torsion anti-oriented K9 in **Twisted ribbon** view. Both the positive mKdV and negative sine–Gordon flows are available.
**Browse examples** and **Model lab** open two tabs of **Choose model**.
Select an example to load it, or choose **Customise** beside an exact family
to adjust its parameters before loading. Switching tabs keeps the search
results and the preview. **Motion** opens with **Interactive geometry**,
followed by model information and appearance. The 3D viewport keeps the
playback controls, flow selector and speed slider available across tabs. In **Analysis**,
**Overview** shows the current plots and diagnostics. Select a vertex in
3D, **Curvature** or **Phase plane** to follow it through a motion.
Use the **Analysis** button at the lower left of the viewport to keep **Motion** controls in the
sidebar while you work. The sidebar **Analysis** tab opens the same tools
with the same settings. Choose one of seven tools in the sidebar or use the
**Analysis view** menu in the dock and on smaller screens. Turn on
**Theory notes** for the mathematical background.
**3D print** contains the fabrication settings and exports. Changing tabs keeps the current model and playback position.

For a first experiment, open **Browse examples → Guided examples**.
The [design record](ROADMAP.md) lists the checks and decisions behind these
tools. The interface uses British English throughout.

## Run it without a server

Open [`index.html`](index.html) directly in a modern browser. A `file://` URL is
fully supported; no HTTP server, package installation or network connection is
required.

This is possible because:

- three.js is vendored in `vendor/` rather than imported from a CDN;
- the application uses ordinary local scripts rather than ES modules;
- the generated `sample-fallback.js` mirrors the canonical JSON catalogue; and
- arbitrary JSON files are read with `FileReader`, by file picker or drop.

Serving the repository root over HTTP is recommended while developing: in that
mode the studio reads each built-in directly from `data/kaleidocycles/`.

## Integrable motion

The three playback icons reverse direction, run or pause, and take a single
step. Reversing changes the direction of time and leaves the selected flow
unchanged. The play and step arrows point in the selected direction.
Press the speed readout to return to 1×. Hover over, focus or tap the
information icon for details of the selected flow. It turns amber to flag
a playback speed limit or a rounding warning.

The state variable is the Cayley curvature

```text
kappa[n] = 2 tan(phi[n] / 2),
```

with the twisted boundary condition `x[n + N] = sign x[n]`. A flow is named
by one integer `j ≠ 0`, as `flow=j` in `src/kaleidocycle/integrable.py`, and
**Flow X(j)** selects it. The mKdV hierarchy `X(1), …, X(N)` uses the same
semi-discrete flows as the Python package:

- `X(1)` and `X(2)` use the explicit local formulae; and
- every higher `X(j)` is generated from the exact gradient of the logarithmic
  twisted-Floquet Hamiltonian and the common Poisson operator, up to the
  finite Cayley–Hamilton bound `N`.

The negative hierarchy `X(−1), …, X(−N)` exists on anti-oriented rings only,
and its entries are disabled on an oriented one. `X(−1)` is the semi-discrete
sine–Gordon flow. **Single step**, **Run flow** and **Reverse** use the
selected field, and `[` and `]` step through the available `j`.

**Animation rate** ranges from 1/128× to 32×. At 1×, playback requests 0.55
units of flow time per second. Faster settings take several integration
steps between redraws. For expensive flows the achieved speed depends on
the time needed for each step. **Single step** uses a finer increment of
0.0012 flow-time units at 1×.

Time integration uses RK4. The negative flows, and the positive flows of order
three and above, compare a full step with two half steps to control the
integration error. `X(1)` and `X(2)` take plain steps and use this check only
when intermediate velocities change rapidly. High orders can require very
small steps, even near a stationary configuration; playback that makes no
visible progress for three seconds stops with a message. The displayed
`t` accumulates the accepted steps. A periodic constraint correction controls
floating-point drift.

A step moves each hinge by at most 0.018 in the variable
`s = 2 asinh(kappa / 2)`, for which `1 + kappa² / 4 = cosh²(s / 2)`. This is
the curvature itself for a gentle bend and `2 log|kappa|` near a fold, where
the curvature and its rate of change are both large while the ring turns
slowly: a ring with `|kappa|` up to 86 is then followed in a fortieth of the
steps that a bound on `kappa` itself would need.

The fields `X(j)` come from a recurrence whose rounding error grows like
`2^j`. From order 8 the flow tooltip reports this error as a
fraction of the field, estimated as `2^(j−1) ε max|kappa| / max|X(j)|`, and
advises a lower order once it dominates. The recurrence of the negative fields
`X(−r)` amplifies rounding errors by a factor of order `(N / pi)²` with each
order, whatever the size of the field; there the error is estimated from the
change of the field when the curvatures move in their last bits. On a critical
circle with `N = 21` it reaches the size of the field at order 12.

The Diagnostics panel updates **Wr** (standard Gauss writhe) and the
normalised self-linking **SL = Wr + Nμ/(2π)** with each flow step or edit;
`2·SL` is the number of half-twists of the hinge ribbon. Anti-oriented cycles
have half-integer SL. Both values display `—` at a detected self-contact or
when the closure error exceeds `1e-6`; the normalisation matches
`SelfCrossing.ipynb` and the paper. (Earlier versions labelled the same
quantity “Lk”.)

**Criticality** is the relative residual of the stationary recurrence

```text
D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n],   lambda = 2 cos(mu) + E2 / N,
```

with `D[n] = 1 + kappa[n]^2 / 4`. It vanishes exactly at torsion-critical
configurations and is of order one for generic rings.

On a torsion-critical ring every flow of either hierarchy is a constant
multiple of the first: `X(j) = beta[j] X(1)`, with
`sum beta[j] t^(j−1) = (1 − 2 lambda t + (lambda² + 4 (J − 1)) t²)^(−1/2)`, and
the sine–Gordon field is another multiple. The flow tooltip
then gives the constant for the selected flow, so a higher flow is seen to be
the same motion along the phase circle at another, possibly negative, speed.

On a known critical circle (a Model lab ring, or an example that records its
family) the studio does not integrate at all, until the pose is edited. Every
flow moves the phase at a constant rate, and for `X(j)` and `X(−1)` this rate
is the closed-form constant times the rate of `X(1)`: the ring is moved along
its circle by that amount, exactly, at every order up to `N`. A flow much
faster than `X(1)` is shown at no more than two turns of the phase per second;
the flow time then advances more slowly, as shown in the flow tooltip. A higher negative flow `X(−r)` has no closed-form constant here: its
rate is read from the computed field while that field is tangent to the
circle, and otherwise the flow is integrated and returned to the circle after
every step.

An integrated flow would not stay on the circles with closing index `j ≥ 2`:
there a perturbation of size `1e-10` grew exponentially under `X(1)` in every
case tried, at rates between 0.1 and 1 per unit of flow time. No growth was
seen on the circles with `j = 1`. These are numerical observations.

## Model lab: exact families

Open **Model lab** from the controls or the example library. Changing the
parameters updates a centre-line preview. Adjust `N`, `m` and `j` with the
integer sliders, the arrow keys or the − and + buttons. Each change updates
the available ranges. If changing the range also changes `m` or `j`, the
adjusted value briefly lights up. A single valid value is marked **fixed**.
With a critical circle on screen, choose **Use current phase** to copy the
normalised phase to the preview.
For the principal family choose at least seven hinges and set `m = 3`.
This fixes `j = 1`. **Generate model** loads
the previewed ring. Escape closes the chooser without loading it.

**Customise** starts from the selected example’s family, including the saved
phase for a critical circle. Selecting the example itself loads the saved
model and its comments. Generating a model creates a new configuration.

The Model lab builds two exact families in the browser (`families.js`).

- **Critical circle.** The circle `Γ(m, j)` of the Jacobi elliptic family
  `kappa[n] = A cn(omega + n delta; k)` with `delta = 2 K(k) m / N`, for a
  winding `3 ≤ m ≤ N − 3` and a closing index `j`. For `m < N/2` the studio
  evaluates the closing angle `Theta(k)` of the frame monodromy in closed
  form, as a sum of `N` arctangents in `kappa[n] kappa[n+1]` with no frame
  transport or unwrapping. It decreases from 0 to `−m pi`, and the studio
  solves `Theta(k) = −2 pi j` for each `j = 1, …, ⌊(m − 1)/2⌋`. For `m = N/2`
  it uses the right-angle circles `k = sin(2 pi j / N)`, `1 ≤ j < N/4`. A
  winding `m > N/2` gives the mirror image of `Γ(N − m, j)`, with the same
  modulus and torsion `pi − mu`. The information line shows `k`, `mu`,
  `sigma = (−1)^m` and the torsion Hessian inertia `(N − m − 3, m − 3, 1)`:
  `m = 3` is the minimum (**Principal family**), `m = N − 3` the maximum, and
  everything in between is a saddle. With six hinges the right-angle circle
  is the whole anti-oriented configuration space: such a ring closes only at
  `mu = pi/2`, and the torsion slider says so.
- **Torus knot.** The explicit oriented ring with `N = 3M` hinges and
  `M`-fold symmetry. Its centre line is the `(turns, M)` torus knot and its
  self-linking `M · turns` grows quadratically with `N`.
  **Motion → Appearance → Ribbon half-width** also shows a conservative
  half-width that leaves clearance between strands of the generated knot.

The phase on a critical circle is measured in turns `t ∈ [0, 1)`, the
fraction of the period `4K`, so that `omega = 4K t`; the readout shows
`ω = t · 4K`. The **Phase on the critical circle** slider moves `t` over one
turn and so traverses the circle exactly. The mirror image of `Γ(m, j)` at
phase `t` is `Γ(N − m, j)` at phase `−t`. The first mKdV flow `X(1)` moves
along the same circle, up to time reparametrisation. The JavaScript elliptic
functions use the AGM and the descending Landen transformation. Its closing
moduli agree with `src/kaleidocycle/elliptic.py` to about `1e-15`: up to
`N = 60` both are within `2e-15` of roots computed with 50 digits.

Under **Share** (⧉), a link records the model in the URL hash.

| Model | Hash |
| --- | --- |
| Critical circle | `#circle=N,m,j&phase=t` |
| Torus knot | `#knot=M,turns`, with `&mirror=1` for its mirror |
| Example | `#sample=key`, with `&mirror=1` for its mirror and `&phase=t` once it has moved along its critical circle |

The phase `t` is in turns, to four decimals. A mirrored circle is the circle
with winding `N − m`, so it needs no flag. An edited pose has no link of its
own: the link then opens the starting model, and a dropped file has none, so
use **Save current pose** for those. A link that names a model outside the Model lab
is refused with a message, and the model on screen stays.

## Shape optimisation

Choose **Analysis → Shape optimisation**, then the objective and whether to minimise or maximise it,
then start the run. The 3D model shows each accepted configuration. The chart
plots the objective against the number of accepted steps, starting at step zero.
You can pause, resume or restore the shape from the start of the run.

For the Bobenko–Suris bending energy E₁, select **Bending at fixed μ**
to stay in the current motion fibre, or **Bending with variable μ** to search
the closed design space. In the latter mode the exact energy law E₁(μ) is
displayed for anti-oriented K7 and K8. Starting from **Generic K8** moves the
ring towards the principal circle; starting from its mirror selects the other
minimising circle. The second Hamiltonian E₂ uses fixed torsion. **Torsion μ**
varies the common angle in radians. Each step preserves ring
closure and the frame boundary condition for the selected orientation.
The search is local. A stationary starting shape can finish at step zero.
A run ends as **Stationary** when the constrained gradient vanishes within
tolerance, as **Converged** when the predicted change of the objective falls
below the numerical tolerance, as **Limit reached** when the torsion angle
comes within 0.08 rad of 0 or π, the range handled here, and as **Stalled**
when no improving step keeps the ring closed.
Use **Motion → Model information & files → Save pose** to save a resulting pose.

## Configuration spaces and elliptic branches

**Configuration space** in the lower-left corner of the 3D viewport toggles
the fixed-torsion diagram. It opens by default on larger desktop screens.
During **Run flow**, the dot follows the displayed pose and the trail shows
its recent path. Click a position in the diagram to pause and move the ring
there at the same torsion. With the diagram focused, the arrow keys move
the pose and Shift increases the step.

| Diagram | What you can explore |
| --- | --- |
| Phase circle | Click the exact elliptic orbit by phase. One turn returns every labelled hinge to its starting configuration modulo rigid motion. At a saddle in a higher-dimensional fibre, the circle shows the critical orbit within that fibre. |
| Two periodic components | For a regular K7 with a verified first-flow period, each circle is one component at the selected torsion. Click either orbit, or use ↑ and ↓ to switch components. The two components join at minimum torsion. |
| Torus period cell | Follow a K8 motion across the cell near minimum torsion. Each pair of marked edges is identified. The cell can cover the torus more than once. |
| Crossing sheets | At the K8 right-angle saddle, select either local sheet. Both sheets contain the critical orbit along the line `v = 0`. |
| Local coordinates | Other regular one- and two-dimensional fibres use an interval or a square in tangent coordinates. Each selection is checked for closure. Playback recentres the chart at its boundary. Use **Recentre here** to continue exploring from a selected pose. |

An isolated pose is shown as a point. For regular fibres above dimension two,
the overlay reports the dimension. Where it cannot resolve a singular fibre,
it reports the available rank information.

**Mobility** gives the degrees of freedom at fixed torsion, modulo rigid
motion. **Flow directions** counts the independent directions of the first
two mKdV fields, X(1) and X(2), at the current pose. Expand **Measurement
details** for the linearised degrees of freedom and the constraint Jacobian
rank. At a critical pose, the linearised count can exceed the mobility.

Use **Browse examples** to open the two-component K7 or the near-minimum K8
torus, then click the diagram to choose a pose. To change the torsion, use
**Motion → Interactive geometry → Torsion angle μ**.

Choose a tool from **Analysis view** to work with the current model. All views run offline.

- **Critical circles.** The complete list of torsion-critical circles of
  regular rings: one circle for each winding `3 ≤ m ≤ N − 3` and closing
  index `1 ≤ j < min(m, N − m)/2`. The chart plots their torsion angles
  against the winding for the current hinge count, or against the hinge count
  for `N = 6, …, 24`; the marker shape is the orientation, the colour the
  closing index, and the mirror symmetry `mu ↦ pi − mu` is visible at a
  glance. Hover over a marker to read its modulus, Hessian inertia and
  critical type, and click it (or use the arrow keys and Enter) to load that
  circle.
- **Hessian modes.** Load a critical circle and measure the
  constrained Hessian at the current phase. Compare its numerical inertia to
  (N − m − 3, m − 3, 1) and select an eigenmode to see its signed hinge tilts.
- **Axis & braid.** Load an elliptic circle. Overlay its axis
  in 3D, inspect a vertex in cylindrical coordinates, and compare the axial
  braid diagram with the meridional projection. Projected crossings carry
  signs when the diagram is regular. In **Screw monodromy at fixed k**, vary
  the trial torsion and compare the measured slope of the rotation angle with
  the negative axial displacement. The 3D ring stays on its closed branch.
  **Pairing ⟨V, A⟩** checks that the axis vector, whose height over each
  hinge direction is `kappa[n]`, pairs with the vector area of the centre
  line to exactly `N`.
  Generated circles report the all-phase knot type or self-intersection when
  the branch is classified. The crossing sum and SL on screen use Studio's
  orientation convention.
- **Continuum limit.** **Compare current branch** compares the selected elliptic
  ring with its smooth limit at the current phase and four hinge counts.
  For a mirror it compares the acute representative. At a right-angle endpoint
  it starts with one extra hinge. Inspect the total torsion, curvature profile
  or centre-line error. **Choose another branch** lets you enter a winding,
  closing index and initial hinge count for any model.
- **Commuting flows.** Compose X(1) with X(2), or with the sine–Gordon flow
  X(−1) on an anti-oriented ring, in both orders from one pose. The readout gives the
  curvature endpoint discrepancy, field speeds, the component transverse to
  X(1), the drift of the third spectral integral and the bending-energy bound
  on the angular margin to a fold. **Flow constants** lists, for the current
  pose, the component of each field along X(1) beside the constant predicted
  for a critical ring, and the relative size of the transverse remainder: it
  vanishes on a critical circle and is of order one on a generic ring.

## Analysis plots

- **Curvature** displays the current `kappa[n]` as bars. The ticks show the
  start pose, or reference A when the vertex numbering matches. On an elliptic critical circle the first flow translates the curvature profile in phase.
- **Phase plane**: the pairs `(kappa[n], kappa[n+1])` together with the QRT
  biquadric `(1 + x²/4)(1 + y²/4) − (lambda/4) x y = J`. At a critical
  configuration every pair lies on the curve; generic rings scatter off it.
- **Closing Θ(k)** uses the current model’s elliptic branch by default and
  highlights its closing index. Select **Branch → Model lab preview** to plot
  another branch, including when the model has no identified elliptic branch.
  Adjust `N`, `m` and `j` beside the plot. These are the same controls as in
  Model lab, so you can open it and generate the branch you just inspected.
- **Spectrum**: the closing defect `D(nu) = 3 − tr(F[N](nu) H)` of the chain
  with the current curvatures and trial torsion angle `nu`, where
  `H = diag(1, sigma, sigma)`. A closed ring is a zero of order at least four
  at `nu = mu`, with leading coefficient `|A|²` for the vector area `A`; the
  dotted curve is that quartic. Every flow preserves the whole curve, so it
  stays on its faint initial copy during playback and moves only when the
  shape is edited.

## Follow a vertex, compare poses and record a trace

Hover for a preview. Click or tap a vertex, a curvature bar or a phase-plane
point to keep its index selected. Focus the canvas or either plot and press
← or → to change index, Home or End to jump to an endpoint, and Escape to
clear the selection. The last pair on the phase plane uses
`κ[N] = σ κ[0]`, including the sign change for an anti-oriented ring.

In **Motion → Appearance**, **Vertex trail** keeps up to 96 recent positions
of the selected vertex in the displayed frame. **Motion vectors** draws
orange arrows for the active flow, reversing with playback direction, or
blue arrows for the selected mode in **Analysis → Hessian modes**.
Measure the mode again after changing the pose. Translation and rigid
rotation are removed. The longest arrow is scaled to half an edge, so
compare relative lengths within a frame. Arrows require a geometric view,
at most 60 hinges and a non-zero deformation.

**Pin A** keeps the current pose as a comparison without changing the clock
or the start. For matching vertex labels, a dashed centre line aligns with
the current model and the readout gives differences from A. On a wide
viewport choose **Split** and rotate either side to move both cameras.
Different source models can still be viewed side by side. Studio suppresses
vertex differences when the correspondence is unknown. Use **Repin A**
to replace A or × to remove it.

Open **Trace**, choose a quantity and run the flow. Drag across the plot or
use the arrow keys to restore a sampled pose. The horizontal coordinate is
sample order. Labels show phase in turns on a critical circle and flow time
elsewhere. Repeated times are possible after reversals or resets. A change
of flow breaks the line. Undefined values leave gaps. Choose **Strand gap**
before recording to measure non-adjacent edge distances.

- **κ · X(1) vs X(2)** computes two trajectories from the displayed pose
  on a common grid of 161 samples over 0.30 units of flow time, up to
  60 hinges. Scrubbing follows the solid curve. The other flow is dashed.
- A trace holds the last 500 samples. Closing it stops sampling. If you
  resume from an earlier sample, **⇄** swaps between the new run and the
  previous one. Changing model can clear the trace, so save important
  measurements with **CSV** first.
- CSV retains the sample number, flow, time, signed change in clock reading
  (`delta_time`), phase where known, μ in radians, selected curvature,
  energies and changes from the first retained sample, Wr, SL, closure error
  and any measured gap or comparison.
  Missing quantities are blank. Sampling follows rendering and can miss a
  contact between frames.

## Mirror duality and display tools

**Motion → Interactive geometry → Mirror** (key `M`) applies `B[n] ↦ (−1)^n B[n]`: `mu ↦ pi − mu`,
`sigma ↦ (−1)^N sigma` and `SL ↦ N/2 − SL`. The torsion Hessian inertia swaps its
first two entries. To see a mirrored torus knot or example, load it and
press **Mirror**. Existing links to mirrored models still work.

Use the selector beneath **Kaleidocycle Studio** to switch between **Tetrahedra**,
**Twisted ribbon** and **Printable links**. Each ribbon link has constant width
and twists from one hinge axis to the next. On an anti-oriented ring its two
edges exchange sides after one circuit. **Ribbon half-width** sets the half-width
in units of the centre-line edge length. Choosing a library example or generating
a model in Model lab fits the width to the size of the ring, the spacing
between strands and the folds at its hinges. Contact examples retain a visible
band. You can narrow or widen it under **Motion → Appearance**. The width stays
fixed during playback, phase changes and editing. Regenerating a model fits its
new starting pose.

The Appearance card can colour links along the ring, by curvature (a diverging
map of `kappa[n]` at each hinge), alternately, or in one colour. **Remove rigid
drift** shows each frame by the rotation that best matches the previous one
(Horn's quaternion method), so a motion is seen without its overall
spin. This only affects the display; exported JSON is unchanged.

The view tools reset the camera (`V`), toggle turntable rotation (`A`) and
list the keyboard shortcuts (`?`). Pinch or use + and − to zoom. `Space` runs or pauses the flow, `.` takes a single step, `B`
reverses it, `[`/`]` select the previous or next flow `X(j)`, `R` returns to the start pose, and
`P` switches between the printable links and the last geometric view.

## Present, save and share

Press `F` for presentation view and Escape to leave. Open the desired diagram
before presenting. A narrow screen places the controls and plot below the
model. On larger screens the viewport reserves space for the diagram.

**Figure & video** (⇩) saves the 3D view alone or includes the visible
Overview plot or Trace, together with the model, flow and clock reading.
Choose **White paper** for a light figure or **Transparent** for a PNG with
an alpha channel. Both omit the floor and grid. **Record clip** uses the
browser's WebM or MP4 encoder. Changing the viewport size during recording
fits the 3D image within the original frame and preserves its aspect ratio. Press ● to stop. For geometric views on
a critical circle with a known non-zero closed-form rate, **Record one
phase turn** runs the chosen flow in the selected direction for one phase
period and stops automatically. It aims for six seconds of video regardless
of the speed slider. This records a turn in phase space. The camera and
rigid alignment can still change the apparent orientation.

Open **Share** (⧉) to see what a link can reproduce. A local link needs the
same file path. **Save current pose** writes a standard model JSON for
Python or Studio. **Save scene** also keeps the start, camera, width,
appearance, playback settings, selected vertex and analysis view. Reopen a
scene with **Open pose or scene** or drop its file into Studio. Scenes open
paused. Edit history, pinned references, traces, measured modes and print
settings are outside the scene format.

## 3D-printable links

Opening **3D print** previews **Printable links**. Use the view selector or
`P` to switch back. Selecting a design or assembly method also opens the
preview. All links share the current torsion and dimensions in millimetres.
The preview follows the model during edits and playback.

Choose once at the top of the panel. Under **Print in place**, **FDM**
opens the [filament designs](#fdm--print-in-place) for the current model
and **SLS** exports a connected powder-bed assembly. Under **Separate
parts**, choose **Pins** or **Snap-in**. The latter two methods and SLS
work with general rings and share the four link designs below. FDM uses
**Ribbon** for the continuous strip and offers the same three decorative
choices with filament hinges. Hover over an underlined setting, focus it
or tap it for fitting advice.

**Edge length** is the distance between successive hinge axes.
**Hinge length** is the full ribbon width along an axis in millimetres
(`ribbon_width` in the CAD model). Set these independently. The geometric
view's **Ribbon half-width** is a separate display setting.

| Design | Geometry |
| --- | --- |
| Solid plate | A continuous twisted plate |
| Open frame | A large opening with four rails |
| Diamonds | Three tapered openings with webs between them |
| Captive ring | A loose ring held in two slots on each plate |

The last option adds an ornament to each link. To print all the hinges
already connected in a powder bed, select **SLS** with any design.

### Separate parts

**Pins** and **Snap-in** use the hinges from
[`cad.py`](../src/kaleidocycle/cad.py). **Parts on plate · 3MF** lays out the
links and any pins around the centre of a 256 mm bed. If a set needs more
than one plate, select and save each numbered plate. The filenames record
the plate number and the total. **Link · STL** exports
one link in its printing orientation. **Assembly · STL** shows the assembled
pose for reference. Check bridges and supports in your slicer, especially
above the openings. STEP export requires the Python package.

**Clearances & gaps (mm)** applies to the preview and both file formats.
**Defaults** restores dimensions and gaps while preserving the design and
assembly method. With pins, reduce **Pin hold** by 0.01 mm if the pin slides
out. For sideways play reduce **Pin turn**. For sliding along the axis
reduce **Knuckle gap**. Start with 0.05 mm steps for the last two, reversing
the adjustment if rotation binds. On snap-in joints reduce **Knuckle gap**
for wobble and use **Snap gap** for flex during assembly. The two methods
remember their knuckle gaps separately.

| Studio setting | Where the space is measured | Default (mm) | Python CAD setting |
| --- | --- | --- | --- |
| Knuckle gap | Along the hinge axis, between adjacent knuckles | Leave blank for 0.4 with pins or 0.2 with cones | `hinge_gap` |
| Plate-edge gap | Between the hinge barrel and the mating plate edge | 0.4 | `gap` |
| Pin hold | From a pin corner to the bore that holds it | 0.09 | `pin_fit_clearance` |
| Pin turn | From a pin corner to the bore that turns around it | 0.3 | `pin_clearance` |
| Snap gap | Behind the socket so the knuckle can flex during assembly | 2.25 | `snap_gap` |
| Ring gap | Around the captive ring inside the plate slots | 0.5 | `ring_gap` |

### FDM · print in place

**3D print** defaults to **FDM** with **Ribbon** selected. The reference
printer is a Bambu Lab P2S with a 256 mm bed, 0.4 mm nozzle, PLA Basic
and 0.20 mm layers. The print panel uses the current Studio model.
Choose N, winding and closing index in **Model lab**, load a file or edit a
configuration before opening **3D print**.

**Browse examples → 3D print** offers nine Ribbon builds sliced for the
P2S. Selecting one explicitly loads the model, dimensions and joint
clearance and opens the print panel. The library lists approximate model
dimensions and estimated PLA including support. **Customise** opens the
family in Model lab without loading it.

**Ribbon** (default) follows the centreline with a 2.7 mm thick twisted
strip. **Hinge length** ranges from 15 to 60 mm in 0.1 mm steps. The nine
library presets use 16.8 mm. The strip is 0.2 mm narrower than the hinge
at the ends and 2.9 mm narrower in the middle. Changing the hinge length
rebuilds the bearings and the strip, preserving axle diameters and joint
clearance. Above 16.8 mm the opposed cone seats move apart to limit
rocking at the edges of the strip. Shorter hinges can help if links touch. A steep spindle may
need a longer hinge to fit both tapers. Wide, tightly twisted strips can
be thin near the edges even with a 2.7 mm cross-section. Inspect the
outer walls in the slicer and try a shorter hinge or a longer edge if
the walls have gaps. Test the joints again after changing dimensions.
The default edge is 34 mm and **Joint clearance**
starts at 0.40 mm. The K7 occupies 78.6 × 78.6 × 34.9 mm
and the K9 occupies 106.2 × 106.0 × 29.9 mm before adding supports.
The planner uses opposed conical pivots up to 35° from horizontal and
a flared spindle in a double-tapered sleeve from 55° upwards. The minimum
angle for this spindle also depends on hinge length and clearance. It is
about 59° for a 15 mm hinge at 0.40 mm clearance. On flat builds with upright
spindles the bottom 0.3 mm is trimmed to seat the ribbon ends on the bed.

**Open frame**, **Diamonds** and **Captive ring** use the same hinges and
removable supports as Ribbon. Changing between these four designs keeps the
model, edge length, hinge length and joint clearance. **Open frame** leaves
one window, while **Diamonds** cuts three tapered openings that follow the
twist. Remove the supports from the openings before turning the links.

**Captive ring** threads a loose ring through two slots in each strip.
The gold colour identifies the ring in the preview only. Its nominal radial
gap is 0.70 mm, independent of **Joint clearance**. The outer diameter is
at most 12 mm and decreases on short links to leave room for adjacent
rings. At each checked pose the planner includes the volume each ring
sweeps along its rail from stop to stop. It also checks neighbouring links
at their extreme bends on a critical circle. Tilt and sideways play remain
untested. The print itself keeps the rings centred.

Support can enter the 0.70 mm gaps even with build-plate-only supports.
Inspect the slot layers in the slicer. Check access from outside and look
for unsupported first layers of the rings after any support edits. Use
**Test joints · 3MF** to check that you can clear both slots and slide each
ring without damaging the rails.

Studio probes vertical paths from the underside of each ring to the
plate. If all sampled paths through the bottom 0.4 mm are blocked, the
planner tries other orientations. **Limited support access** means that
no sampled point in the bottom 0.2 mm had a clear approach with 0.55 mm
of XY room. This check estimates access. The slicer decides where the
support actually goes. The trial favours a ring with restricted access.
The trial rests on its own lowest point, so its layer heights can differ
from those of the full print. Inspect both previews.

- Add removable supports in the slicer. The 3MF contains geometry only.
  Expand the support settings below **Link design**. In Bambu Studio start
  from the P2S **0.20 mm Standard** profile with 15% infill.
- Enable **Normal (auto)** supports with **Snug** style and **On build
  plate only**. Set **Support/object XY distance** and **First layer gap**
  to 0.55 mm and **Top interface spacing** to 0.25 mm. Disable
  **Independent support layer height**. The test used a 30° threshold,
  0.20 mm top and bottom Z distances, two top interface layers and auto brim.
  Apply the same settings to the sample and the full ring. The library
  uses 0.40 mm clearance and 34 mm edges, except for the K24 (29 mm).

  | Preset | Adjustments to the P2S setup |
  | --- | --- |
  | K6 | Three wall loops |
  | K7 | No further adjustments |
  | K8 | Arachne, top interface spacing 0.30 mm, Detect narrow internal solid infill off |
  | K9 Ribbon, Diamonds and Open frame | Classic, outer wall width 0.42 mm |
  | K9 Γ(3, 1) Captive ring | Classic, outer wall width 0.42 mm, threshold 22° |
  | K9 Γ(6, 1) Captive ring | Classic, outer wall width 0.45 mm, top interface spacing 0.30 mm |
  | K10 Ribbon and Captive ring | Classic, outer wall width 0.45 mm, top interface spacing 0.30 mm |
  | K12 Ribbon | Arachne |
  | K12 Diamonds and Open frame | Classic, outer wall width 0.40 mm, top interface spacing 0.20 mm, Detect narrow internal solid infill off |
  | K12 Captive ring | Arachne, outer wall width 0.40 mm, threshold 22° |
  | K20 Γ(4, 1) Ribbon and Captive ring | Same settings as K8, outer wall width 0.42 mm |
  | K20 Γ(5, 2) | Tree (auto), Default style, XY distance 0.60 mm, first layer gap 0.55 mm, Detect narrow internal solid infill off |
  | K24 Γ(6, 1) | Classic, outer wall width 0.50 mm, top interface spacing 0.20 mm, Detect narrow internal solid infill off |

- For K12 Ribbon with **Hinge length** changed to 20 mm, keeping the 34 mm edge
  and 0.40 mm clearance, use Arachne with 0.40 mm outer wall line width,
  a 35° support threshold and 0.20 mm top interface spacing. The support
  guide updates automatically.
- These settings are specific to the listed designs and dimensions.
  For example, at 60 mm edge and hinge lengths, the K12 Captive ring
  three-link sample had two unsupported paths with the standard-size
  recipe. Classic with 0.42 mm outer walls and a 35° threshold cleared
  both in the sample. Recheck the complete assembly separately.
- Check that each link starts on the bed or above support, that the
  mating faces remain clear and that the supports can be reached from
  outside. Keep the assembly together at 100% in its exported orientation.
  The browser checks the model. It cannot inspect the slicer's supports.

**Support-free** uses integral feet and a rising arch on each spatial
link. The bearings depend on the build direction and have no common
ribbon width. Start at 56 mm and 0.40 mm clearance. Disable supports and brims.

- For an elevation α ≤ 33° the fork has two inward cones of half-angle
  at least α + 45°. For α ≥ 57° a flared spindle runs in an hourglass
  bore with taper half-angle below α − 45°. The pin and post widen
  towards one another above the sleeve. The planner checks bed contact,
  downward slopes and overlap of each new cross-section island with the
  preceding layer at 0.20 mm.
- With **Optimise phase** on for right-angle circles Γ(N/2, 1), the nearest
  of the four flat phases (0, ¼, ½, ¾ turns) puts all links on the bed.
  This option uses a 32 mm default edge and alternating vertical and
  horizontal hinges. For a flat K8 select N = 8, winding 4 and closing
  index 1 in Model lab.

**Position and motion.** On a critical circle, **Optimise phase** samples
the same family at different phases. It checks all pairs of complete
meshes in 24 poses. The spatial planner also checks the two extreme bends
at each hinge. It favours low builds and axes away from 45°.

Clear **Optimise phase** to keep the displayed shape. For a general or
edited model outside a known circle this happens automatically. The
planner checks closure and looks for a build direction using the current
vertices and signed hinge axes. **Current pose only** means the gaps have
been checked in this pose alone. Pause the flow to export. Moving the
model invalidates the previous result.

The bounded search may miss solutions. For a ring with unsuitable hinge
angles, contacts or an excessive footprint, try **Pins** or **Snap-in**
on the same model.

**Bed view** pauses at the chosen phase and aligns the viewport with the
build plane. The top view shows the orientation for **Assembled ring · 3MF**
and **Ring · STL**, even during playback. **Recalculate** includes the
current phase in a new search. Set **Bed side** to the usable width in mm,
allowing for margins, supports and any brim. Use the shorter side for a
rectangular bed. Check build height and exclusion zones in the slicer.

**Fits 1 plate** compares the unrounded mesh dimensions in the chosen
print pose with the bed. The 256 mm P2S setting also checks height.
Supports and brim are excluded. Oversized rings cannot be exported as
one FDM build. The joint test is checked separately. **Fit unknown**
means there is no measured print pose yet.

**Trying a print**

1. Export **Test joints · 3MF** first. This gives three adjacent links in
   their build orientation, or two short samples for flat Support-free
   assemblies. Use the same material and settings as for the complete ring.
2. Let the parts cool and remove all external support. Check that each
   hinge turns freely and stays captive. For wobble or a loose cone, reduce
   **Joint clearance** by 0.05 mm. For example, try 0.40 mm if 0.45 mm felt
   loose, then 0.35 mm if needed. If stiff, clear any trapped support and
   check first-layer spread before increasing the clearance by 0.05 mm.
3. Print the assembly. Gently free each joint individually before attempting
   the first full turn. Sampling the ideal motion cannot certify continuous
   clearance, strength, fit or the effect of play in a physical mechanism.

All nine Ribbon presets and their three-link samples were sliced
on the P2S profile above, as were the K7 and K9 trials at 0.35 mm.
Open frame, Diamonds and Captive ring were each sliced for K9 and K12
Γ(3, 1), including the trials, at 34 mm edge length, 16.8 mm hinge length
and 0.40 mm clearance. Captive ring was also sliced for K9 Γ(6, 1),
K10 Γ(3, 1) and K20 Γ(4, 1) at these dimensions. For other models and dimensions use the settings as
a starting point. The Support-free spatial K7, K8, K9, K10, K12 and K12 with
winding 4 were previously sliced on an A1 with supports off. All designs
remain prototypes. No physical print or support removal has been tested.
See Prusa's guidance on [overhangs and short bridges](https://help.prusa3d.com/article/modeling-with-3d-printing-in-mind_164135?product=prusaslicer)
and [first-layer expansion](https://help.prusa3d.com/article/elephant-foot-compensation_114487?product=mk3).

### SLS · print in place

This experimental Studio design targets SLS powder beds. Each link has a
4 mm round axle joined to its lower knuckles. The upper sleeves of its
neighbour surround this axle and are retained at both ends. Radial holes
give access for powder removal. The symmetric hinge works at the reversed
closing axis of an anti-oriented model.

- The size indicator beside **Export** compares the current assembly,
  including any captive rings, with a 256 mm reference cube. This is
  advisory since powder beds vary in size.
- **Joint clearance** sets both radial and axial spacing. The starting value
  is 0.7 mm. The plate-edge gap is 0.25 mm larger, and the optional ring gap
  is 0.3 mm larger. These dimensions are starting points for trials. The
  [Formlabs Fuse design guide](https://formlabs.com/white-papers/fuse-series-sls-design-guide/)
  gives 0.6 mm for integrated features over 20 mm². Consult the print provider
  about tolerances, accessible powder removal and build volume.
- **Joint test · 3MF** makes a straight pair of links with the selected hinge
  and dimensions. Print this first to test the fit. No physical print has
  been verified. The general spatial assembly assumes a powder bed and
  may require inaccessible supports on an FDM printer.
- **Assembled ring · 3MF** keeps the whole ring in one build item, with
  separate solids positioned in the current pose. **Assembly · STL** exports
  the same placement with the lowest point at bed height. Preserve the
  relative placement and scale during slicing.
- Both formats check the hinge alignment and the gaps between all link pairs,
  including the closing hinge and the axle surfaces, in the export pose.
  Insufficient clearance stops the export and highlights the closest pair.
  Try reducing hinge length, increasing edge length or changing phase. A hinge length of
  25 mm and edge length of 29 mm pass the pose check for the classic K6
  sample. The minimum-torsion K9 passes at 43 mm and 29 mm.
- These tests concern geometry. They cannot establish actual fit, friction,
  load capacity or complete removal of powder. The captive ornament is
  checked at its modelled position only.

### Motion clearance

Set **Warn below (mm)** to the distance below which **Check contacts**
flags a pair of links (default 0.4 mm). The check traces the selected flow from the current pose
(in short slices, so the page stays responsive and a change of pose or flow
cancels it; on a known critical circle it samples the circle itself)
and measures, as `check_kaleidocycle_clearance` does, the smallest gap between
links that do not share a hinge (in up to 72 poses) and between adjacent links
away from their shared hinge. Two adjacent links are placed relative to each
other by the fold angle at their hinge alone. When a measured gap falls below
the limit, Studio pauses at the closest measured pose and opens the printable
links in the viewport. The two highlighted links are numbered, and the
viewport shows their gap in millimetres alongside the required clearance.
After moving the ring, choose **Closest pose** to inspect the pair again.
A passing check leaves the ring at its current pose. When a check or
**Closest pose** jumps to another configuration, Undo returns to the pose
and clock from just before the jump.
This threshold only changes the contact warning. The sampled motion
check excludes the immediate hinge region. For **SLS**, the additional
checks above apply to the export pose.

The geometry engine, manifold-3d (Apache-2.0), loads on first use from
`vendor/manifold-classic.js`. That file is the npm package's `manifold.js` and
`manifold.wasm`, repackaged by `python scripts/vendor_manifold.py` as a classic
script with the WebAssembly embedded, so the card also works from `file://`.
The original solid pin, cone and captive-ring test links agree with the
build123d models to 0.2 % in volume and 0.02 mm in
bounding box, and the contact check reproduces the Python results
(`node test_print.js`).

## Interactive initial geometry

At the top of **Motion**, **Interactive geometry** groups vertex dragging,
torsion, phase, **Mirror** and the start pose controls. **Drag vertices** enables editing with the white handles. It starts off on touch
screens so you can orbit the ring with one finger and zoom with two. The phase slider appears for identified critical
circles. It reads **Off circle** if an edit takes the pose off the circle.

Click the value above a slider to enter μ in radians (for instance `pi/2`)
or phase in turns (for instance `1/4`). Press Enter to apply or Escape to
cancel. You can also drag the phase circle in **Configuration space**.

**Undo** and **Redo** (⌘ or Ctrl with Z, adding Shift to redo) restore
up to 48 edits. A drag, a slider gesture, an uninterrupted run, an
optimisation, a mirror or a model load counts as one action. For individual
poses within a run use **Trace**. Undoing a shape change on the same model
keeps subsequent comments, camera changes, ribbon width, flow choice and
vertex selection. Undoing a drag with its vertex still selected also restores
the previous selection. The geometry editor operates on curvature coordinates.

### Pulling a vertex

Select a white centre-line handle and drag it in the screen-facing plane. At
each update the editor:

1. differentiates closure and monodromy with respect to all curvatures;
2. constructs the tangent-space projector of those six constraints;
3. solves for the closest motion of the selected vertex within that tangent
   space; and
4. projects the result back onto exact closure and monodromy.

The selected point follows the pointer only as far as the local configuration
space permits. The rest of the ring moves coherently and constant torsion is
preserved by reconstruction. At a torsion extremum the closure equations are
degenerate and the projection converges only linearly, so it is completed when
the pointer is released. A message in the 3D viewport then reports whether
the constraints were restored.

### Changing torsion

On an anti-oriented K6, the slider is disabled because closure fixes
`mu = pi/2`. For other models, the torsion-angle slider changes `mu` by continuation. Each small change in
`mu` is followed by a least-norm curvature correction. If the requested value
leaves the current local branch, the previous valid configuration is restored
and the interface reports that the limit was reached. The slider covers half a
radian on either side of the ring's torsion, stays at least 0.08 rad from 0 and
π, and re-centres when it is released.

### Start pose

**Return to start** pauses playback and restores the pose at `t = 0`.
Initially this is the loaded model. **Set as start** pauses playback,
uses the current pose as the new start and sets the flow clock to zero.
**Restore previous start** restores the previous start point and elapsed time while leaving
the displayed shape in place. A link that specifies a phase starts at that
phase. Choose **Reload** in the library to restore the saved example.

### Exporting a pose

If you set a new start after a flow or mirror a moved model, check the
scope shown by **Share**. When the model link would open a different shape,
save the pose or scene. If the flow clock starts at a custom shape, Studio
marks the export as edited so its times cannot be mistaken for an evolution
from the original example.

**Save pose** writes the constrained configuration in the package's usual
`hinges`, `tangents` and `curve` format. A pose reached by a flow away from a
critical circle is saved as `<name>_flow` with `flowed_from` and `flow_times`
in its metadata: the total time of each flow `X(j)` used, keyed by `j` in
decimal, for example `{"1": 0.62, "3": -0.05, "-2": 0.1}`. The flows commute,
so these totals determine the pose: integrating each of them for its time
with `integrate_curvature_flow(…, flow=int(j))` in Python, in any order,
gives the same curvatures. On a critical circle a flow only moves the phase,
which is recorded instead in `family_parameters`:
`{"family": "cn", "N", "m", "j", "k", "phase", "phase_period"}`, with the
winding `m` of the circle displayed (`m > N/2` for a mirror circle) and the
Jacobi phase `phase = 4K t` in `[0, phase_period)`. An edited or optimised
pose is saved as `<name>_edited`.

## Built-in data

The repository-level `data/kaleidocycles/` directory is the single source of
truth. It contains exact torsion-critical and knotted models (below), the
K7–K9 Möbius configurations, a counterexample, an explicit theta solution and
three generic samples, including the non-critical, anti-oriented K15 used in
`IntegrableDeformations.ipynb`. The generic configurations were selected from
many feasible seeds using separation, spatial extent and three-dimensionality,
so they read as open rings instead of collapsed tangles. The generic K15 example
exposes a five-dimensional span of independent hierarchy motions.

Choose **Browse examples** at the top of the controls and select a topic.
Expand a family or phenomenon to see its examples and previews of their
saved centre lines. Search within the current topic by name,
hinge count (for example `K12` or `N=12`), or knot type such as `T(2,5)`.
Selecting a result loads it. Reopening the chooser preserves the query,
expanded groups and scroll position. When no result matches a supported
hinge count, the chooser offers to open that N in Model lab.

### Guided examples

Choose **Guided examples** to work through a question with the actual plots
and controls. **Exit & restore** returns to the previous model, view, pinned
pose, trace and both history stacks. Undo applies to your edits within the
current step. **Keep pose** at the final step continues with the example and
records one undoable model change.

| Question | Experiment |
| --- | --- |
| Do the flows point in the same direction? | Compare K9 and a generic K15. On K15 at t = 0.30, κ₆ is about −0.972 for X(1) and +1.161 for X(2). |
| What changes at a crossing? | Use **Contact** on the self-crossing K12. Edges 0 and 6 meet at t = 0.002. SL changes from 4.5 to 2.5 and Wr and SL are undefined at the event. |
| Does minimum energy imply one degree of freedom? | Inspect the mobility and critical orbits of K8 and K10. |
| How does the ring approach a smooth curve? | Compare the K9 and K48 branches in the continuum view. |

The featured exact models, regenerated by
`python scripts/build_featured_samples.py`, are:

| Sample | What it shows |
| --- | --- |
| Classical K6 · right-angle circle | The hexagonal toy: `N = 6`, `mu = pi/2`, the right-angle circle `m = 3`, `j = 1`; half-width `1/√2` gives regular tetrahedra |
| Principal K7 · minimum torsion | The global torsion minimum `mu_7 = 0.40455 pi`, inertia `(1, 0, 1)` |
| Principal K48 · continuum limit | `k ≈ k_inf`, `N mu ≈ C_inf` |
| Elliptic K11 · oriented saddle (m = 4) | Inertia `(4, 1, 1)` |
| Elliptic K11 · (2,5) torus knot | `m = 5`, `j = 2`, `SL = 15/2` |
| Elliptic K17 · (3,7) torus knot | `m = 7`, `j = 3`, `SL = 35/2` |
| Right-angle K8 · oriented energy minimum | `E1 = 4 log 2`, two-dimensional fixed-torsion fibre |
| Right-angle K10 · energy-minimising circle | Energy inertia `(4, 0, 1)`, four-dimensional motion fibre |
| Torus-knot K15 · SL = 10 | Explicit oriented `(2,5)` torus knot; its mirror has `SL = −5/2` |
| Analytic K10 transverse contact | One isolated crossing of the first mKdV flow at right-angle torsion |
| Right-angle K10, twice around | A torsion-critical circle that self-intersects at every phase |
| K9 unknots with one or two half-twists | Rounded representatives of two closed configurations with rational certificates |
| Reflection-symmetric K9 unknots | One or two half-twists at torsion cosine −3/4 or 1/2, respectively. The radical construction reduces closure to one scalar equation. |
| Acute K12 transverse contact | Edges 0 and 6 meet on the first mKdV flow at torsion 6/5. The displayed ring starts 0.002 time units before contact. |
| Planar resolutions K12 and K14 | Two and one half-twists on unknots, obtained by resolving planar crossings with the first mKdV flow |
| Acute K11 with one curvature sign change | A regular anti-oriented example outside the torsion-critical locus |

The knot type is known at every phase for both the
five-lobed branch at `N = 11, 12, 14, 15, 16, 17` and the seven-lobed
branch at `N = 17, 20`. For `N = 3m`, a three-edge cell gives the
torus-knot type directly when the two winding numbers are coprime. The optimised
Möbius K7–K9 samples are the mirrors of the principal family. Their torsion
`pi − mu_N` is the maximum for their monodromy, and their descriptions now say
so.

Select **Knotted K15 · explicit theta solution** for the knotted,
anti-oriented K15 from `ExplicitConstructionWithTheta.ipynb` (`N = 15`,
`m = 5`, `t = 0`, `cos(mu) ≈ 0.649663`). It is the `j = 2` closing branch of
the `m = 5` cn family, an all-phase `(2,5)` torus knot. Its canonical sample is
`explicit_k15_knotted.json`; the generating theta parameters are recorded in
`metadata.theta_parameters`. Reconstruct it with
`kaleidocycle.theta.theta_binormals(v, z, r, y, N, t)` and
`Kaleidocycle(binormals, -1)`; using the binormals directly preserves the
frame at the zero-curvature vertices of this initial state.

With a server running from the repository root, the browser loads
`data/kaleidocycles/catalog.json` and its JSON entries directly. Direct-file
mode cannot fetch neighbouring JSON under browser security rules, so it uses
`sample-fallback.js`, a generated mirror of exactly the same files.

Notebook code reads a shared sample with `Kaleidocycle.sample(name)`, for
example `Kaleidocycle.sample("generic_k15_noncritical")`, and promotes a
result to the catalogue with `export_sample`:

```python
from kaleidocycle import Kaleidocycle, export_sample

ring = Kaleidocycle.random(
    15,
    sign=-1,
    seed=3,
    name="my_named_sample",
    comment=r"The anti-periodic hinges obey $B_{n+15}=-B_n$.",
    metadata={"kind": "generic"},
)
export_sample(ring)
```

**Edit example comment** edits the notes for the loaded example. **Save pose**
saves the source text in the top-level `comment` field. Surround inline TeX
with `$…$` or `\(...\)` and display equations with `$$…$$` or `\[...\]`.
KaTeX 0.19.1 and its auto-render extension are bundled in `vendor/` under the
MIT licence. They render native MathML in both hosted and direct-file mode.

After adding or changing a canonical file, rebuild the catalogue and direct-file
fallback:

```bash
python scripts/build_web_samples.py
```

## Files

- `index.html` — the British-English interface; `studio.css` — its responsive
  styling.
- `studio-*.js` — the Studio itself, plain scripts that share the namespace
  `window.KaleidocycleStudio` and load in this order:
  - `studio-session.js` — the namespace, the controls, the state of the
    session and the loading of a model;
  - `studio-scene.js` — three.js rendering, the camera and pointer gestures,
    picking and the rigid display alignment; the scene is drawn when
    something changes, not in every frame;
  - `studio-print.js` — the printable-link preview and its contact check;
  - `studio-analysis.js` — the plots, diagnostics and **Analysis view** tools;
  - `studio-flow.js` — the flow `X(j)`, playback and the phase on a critical
    circle;
  - `studio-sources.js` — examples, the Model lab and mirror duality;
  - `studio-permalink.js` — the URL hash;
  - `studio-io.js` — files, export, capture and recording;
  - `studio-fdm.js` — filament printing controls and the bed preview
  - `studio-history.js` — model snapshots, undo and redo
  - `studio-compare.js` — reference A, alignment and the shared camera
  - `studio-trace.js` — sampling, playback of stored poses and CSV
  - `studio-guides.js` and `studio-guides.css` — guided examples and controls
  - `studio-vectors.js` — flow and Hessian displacements in 3D
  - `studio-main.js` — keyboard shortcuts, tabs and the animation loop.
- `studio-format.js` — vector helpers and number formats shared by the Studio
  and the labs (`window.KaleidocycleFormat`).
- `optimizer-ui.js` — optimisation controls and objective history.
- `example-library.js` — the model chooser, catalogue search and centre-line previews.
- `sim.js` — server-independent curvature model, constraints, flows,
  criticality diagnostics and display alignment; it can also be loaded by Node
  for mathematical tests.
- `families.js` — Jacobi elliptic functions, the closing angle, closing
  moduli, critical circles and their complete list, right-angle circles,
  torus-knot rings and mirror duality.
- `stationary.js` — the stationary Lax vector and its invariant, the flow
  constants of a critical ring, the closing defect and the vector area.
- `hessian-lab.js`, `axial-lab.js`, `census-lab.js`, `continuum-lab.js`,
  `fibre-lab.js` — the tools of **Analysis view**.
- `configuration-chart.js`, `configuration-orbits.js`,
  `configuration-overlay.js` — the **Configuration space** diagram.
- `printmodel.js` — printable twisted-plate links, pins and captive rings (the
  geometry of `cad.py` on manifold-3d), link placement along the ring,
  contact check, and STL and 3MF writers.
- `fdm.js`, `fdm-pose.js`, `fdm-trials.js` — flat hinges, test joints,
  footprint, mesh and layer checks.
- `fdm-search.js`, `fdm-adaptive.js`, `fdm-compact.js`, `fdm-planner.js`,
  `studio-fdm.js` — spatial directions, inclined hinges, twisted ribbons,
  fit and motion tests, and the FDM panel. Run `node test_fdm_pose.js`
  and `node test_fdm_search.js` for placement checks, `node test_print.js`
  for assembly geometry and `node test_print_plates.js` for large sets.
- `test_sim.js` — Node checks of both scripts against the Python package
  (`node test_sim.js`).
- `test_stationary.js` — Node checks of the closing angle, the list of
  critical circles, the flow constants and the closing defect against the
  Python package (`node test_stationary.js`). The other `test_*.js` files
  check the corresponding tools in the same way.
- `test_print.js` — Node checks of `printmodel.js` against build123d and the
  Python contact check (`node test_print.js`).
- `../scripts/build_featured_samples.py` — exact featured samples.
- `sample-fallback.js` — generated direct-file fallback; do not edit by hand.
- `../scripts/build_web_samples.py` — catalogue/fallback generator.
- `../data/kaleidocycles/` — canonical named JSON configurations and catalogue.
- `vendor/` — local three.js and manifold-3d builds and their licences.
- `../scripts/vendor_manifold.py` — repackages manifold-3d for `file://` use.

The web editor deliberately replaces the old Rapier rigid-body simulation.
That simulation approximated hinge constraints dynamically; the new editor is
instead designed around the closed constant-torsion locus and the integrable
flows studied in the paper.

## Browser regression checks

From this directory, run `node test_studio_history.js`,
`node test_studio_geometry.js`, `node test_studio_guides.js` and
`node test_studio_outputs.js`. These optional tests use Playwright and its
Chromium browser. Set `PLAYWRIGHT_MODULE` to the path of an existing
`playwright` or `playwright-core` installation if needed. A missing browser
or module is reported as a skip. The app itself has no such dependency.

## Self-crossing counterexample

Open **Browse examples → Contact & curvature → First mKdV flow** and select
**Self-crossing K12 · first mKdV flow**.
This loads `counterexample_k12_self_crossing`, an embedded pre-contact
configuration at `t = -0.002` on the certified K12 first-flow orbit. Evolve it
with `X(1)` to explore the crossing.

`notebooks/SelfCrossing.ipynb` executes the interval certificate and provides
static diagnostics and an interactive view. Rebuild the shared sample and
studio's offline fallback with `python scripts/build_self_crossing.py` from
`data/counterexamples/mkdv_self_crossing_k12.json`.
