# Kaleidocycle Studio · design and implementation record

## Scope agreed on 30 December 2026

Keep the application usable offline in a single window. Keep playback,
direction, step, flow and speed in the viewport. Keep Mirror in Interactive
geometry and both entry points to the same model chooser. Retain the current
model when moving to 3D print. Use tooltips or expandable notes for optional
explanations. See the [user guide](README.md) for the controls and file formats.

## Implemented

| Area | What to try | Expected result |
| --- | --- | --- |
| Layout and input | Open the plot next to K9, switch to presentation with F, then change screen width. Try two-finger zoom over a vertex. | The plot has reserved space. The camera follows the available area. A pinch does not drag the vertex. |
| Model discovery | Filter 3D print by K9. Reopen the chooser. Search for N = 47 and open Model lab. Change N, then copy a phase. | The topic, query and scroll position survive reopening. Adjusted m and j light up. Phase transfer is explicit. |
| Geometry input | Click the displayed μ or phase and enter pi/2 or 1/4. Drag the phase circle. | Numeric input and sliders use the same constraints. An unreachable target reports the value reached. |
| History | Undo a drag, a slider gesture, optimisation, playback, a mirror and a model change. | Each action has a single checkpoint. Up to 48 restore the source, pose, start and clocks. A new edit clears redo. |
| Linked geometry | Select a vertex in 3D, Curvature or Phase plane and play. Enable Vertex trail. | Plots retain the label and use κ[N] = σ κ[0]. The trail retains up to 96 positions in the displayed frame. |
| Comparison | Pin A, step, mirror, choose Split and rotate either side. Load an unrelated model. | The start and clocks are independent of A. Overlay and per-vertex differences require matching labels. The two views share a camera. |
| Direction fields | Choose Flow velocity, reverse, then measure and display a Hessian mode. | Arrows omit translation and rotation. The longest arrow is half an edge. A changed shape invalidates a measured mode. Limited to 60 hinges. |
| Trace | Scrub, branch, return with ⇄ and export CSV. Choose Strand gap before measuring distances. | Keep up to 500 samples and one previous run. Labels show phase or time. CSV includes signed clock increments, energy changes and missing readings. |
| Presentation and export | Save the model, a plot or a trace on dark, white or transparent backgrounds. Record one reverse phase turn on K9. | PNG supports alpha. A clip can include the live graph. One-turn recording ends at the starting curvature with one signed period added to the clock. |
| Sharing | Step a generic K15 and open Share. Save a scene, switch model and reopen the scene. | The link warns that it opens the source model. Pose JSON is portable to Python. Scene JSON also restores the camera, playback choices, vertex and plot. |
| Guided examples | Under Browse examples, open Guided examples, try a question, then choose Exit & restore. | Four guides cover flow independence, self-contact, energy minima and continuum limits. The original pose, view, A and Trace return together. |

## Decisions made during implementation

The initial design consultation with Opus and agy covered general interaction
design. A separate review of the implementation is recorded below.

| Suggestion | Decision | Reason |
| --- | --- | --- |
| Opus · recover after editing an earlier sample | ACCEPT with one previous run. Scrubbing only moves the cursor. | This protects the later samples without a branch manager or unbounded memory. |
| Opus · separate return, undo and the comparison pose | ACCEPT the separation. A remains pinned across time resets. Repinning and removing A are outside pose undo. | Restoring an edit should preserve the chosen comparison. |
| Opus · replay stored values and show gaps | ACCEPT. Backwards scrubbing loads snapshots. Reverse integrates in the other direction. | Inverse numerical steps need not reproduce stored values. Undefined Wr and SL must never look like zero. |
| agy · resize the mobile viewport and use a three-position sheet | ACCEPT reserved space and persistent playback. Defer the draggable sheet in favour of a toggle. | A separate draggable sheet would compete with chart scrubbing and pinch gestures. Reassess on physical phones. |
| agy · make A and differences legible | ACCEPT the aligned dashed centre line, ticks, signed differences and fixed-width numerals. Split is available on wide views. | A is one pose. A separate two-flow trace compares trajectories on the same time grid. |
| agy · include context in presentation output | ACCEPT a synchronised plot, cursor, parameter and clock labels, plus a light palette. | Slides keep the quantities and comparison visible without toolbars. |
| Earlier review · spatial directions and cycle export | Added optional 3D arrows and a bounded phase turn for verified non-zero closed-form rates. | Rigid alignment fixes the convention for arrows. Traversing a ribbon boundary twice in space gives no temporal period. |

## Verification and scope

- The local run passed all 11 existing JavaScript suites. The Python
  regression run passed 472 tests with the 19 CAD tests deselected.
  An offline wheel build contained all 43 scripts and styles referenced
  by the page and the separately loaded solid modelling engine.
- The four optional [Chromium checks](README.md#browser-regression-checks)
  cover history, geometry, guides and downloads. All four passed against
  both the working tree and the unpacked wheel using the local file entry
  point. Phone layouts and touch gestures use emulation.
- For generic K15 at t = 0.30, κ₆ rounds to −0.972 for X(1) and +1.161
  for X(2). This is an illustration. Flow rank uses the full fields.
- The built-in K12 contact run has 201 samples. The marked event at
  t = 0.002 is the documented meeting of edges 0 and 6. SL changes from
  4.5 to 2.5 with a missing reading at contact. This marker is specific
  to this example.
- Scene JSON excludes print recipes, undo history, traces, A and computed
  Hessian data. Save important traces as CSV before switching models.
- The package data includes the Studio stylesheets and all FDM modules
  so the same entry point works from an installed package.

## Code review on 31 December 2026

The reviewers inspected the current Studio sources directly. The following
decisions use local reproductions with the offline application.

| Review | Decision | Reproduction and change |
| --- | --- | --- |
| Opus 1 · share and pose provenance | ACCEPT | On generic K15 a step followed by Set as start or Mirror reset the clock. Share now checks the linked geometry. Saving a custom start avoids a misleading list of flow times. |
| Opus 2 · closest pose | ACCEPT | On K6 with Pins, a 1 mm warning limit moved the clock from 0.0012 to about 4.312. Undo now returns to 0.0012, preserving the step before the check. |
| Opus 3 · annotation loss on undo | ACCEPT | Stepping then adding a comment, changing width, camera, flow or vertex lost these changes on Undo. Same-model geometry edits now preserve them. A drag can still undo its own selection. |
| Opus 4 · stretched recording | ACCEPT | Opening Trace changed a 749 × 820 viewport to 749 × 672. The recorder now scales both axes uniformly and moves the markers by the same transform. |
| agy 1 · mirror and catalogue identity | ACCEPT | On self-crossing K12 the first trace sample lost its key and Contact stayed hidden after mirroring twice. The model now has its final catalogue key, mirror flag and metadata before listeners run. |
| agy 2 · transient scene controls and bed camera | ACCEPT | A saved mode had no measurement after loading. The controls now revert to Off for missing modes and on print surfaces. A pending K9 FDM build reset yaw from 0.74 to 0. The restored build now preserves the saved view. |
| agy 3 · failed two-flow comparison | ACCEPT | A simulated failed step left an SL reading under a curvature label. The previous quantity and plot now return together. |
| agy 4 · restored model events | ACCEPT | Changing models during a guide offers Resume. Pinning a mirror and undoing the mirror now keeps vertex correspondence. An unrelated ring of the same size does not gain a correspondence. |
| agy 5 · landscape presentation | ACCEPT | At 736 × 414 the control sidebar left just 416 pixels for the model. Presentation now uses the full width when no diagram is open and keeps a selected diagram visible. |

Additional checks covered a mixed single-flow and two-flow trace after
branching, live measurements between samples, guide history isolation,
restoring the same zoom after the dock opens and tablet playback placement.
The comparison regression scrubs to sample 68, steps, starts another
comparison, swaps back and visits sample 60. This used to access a missing
second curvature array. The restored branch now uses a single curve.

## Follow-up after use

1. Check narrow phones and long sessions on real devices. Evaluate a
   collapsed numeric strip and a resizable plot if the toggle is insufficient.
2. Explore continuous contact detection separately from sampled distances
   and sign changes. Keep the known K12 event as a regression case.
3. Consider authorable teaching sequences once the built-in guides have
   been used in class. Evaluate scene attachments for A, traces or print
   settings, keeping simple pose files compatible with the Python package.
4. Evaluate trajectories of multiple vertices and loops for other families
   only with a clear reference frame and a verified time period.
