# Repository Guidelines

- Layout: `src/kaleidocycle/` (the package), `tests/`, `notebooks/`, `data/`
  (the shared sample catalogue and the self-crossing certificate), `scripts/`
  and `web/` (Kaleidocycle Studio). Keep notebooks thin wrappers around
  functions exposed by `src/`.
- The package root re-exports the `__all__` of every module except `theta`
  through the static table `_EXPORTS` in `__init__.py`; update the table when a
  module's `__all__` changes (`tests/test_package.py` checks it).

## Vocabulary

Code, docstrings and the Studio follow the notation of the papers.

- A ring is its binormals `B`, an array of shape `(N + 1, 3)` with
  `B[N] = sign * B[0]`; the monodromy sign (`1` oriented, `-1` anti-oriented)
  is passed explicitly, and only `Kaleidocycle.from_binormals` infers it.
- Curvatures are the Cayley curvatures `kappa = 2 tan(phi / 2)` of the bending
  angles `phi`; `mu` is the torsion angle.
- Flows are indexed by a non-zero integer `j`: `j >= 1` is `X^(j)` of the
  positive mKdV hierarchy, `j <= -1` the negative hierarchy (anti-oriented
  rings only), with `X^(-1)` the sine–Gordon flow.
- Critical circles are `Gamma_{m,j}` (`critical_circle(N, m, j)`), with
  `3 <= m <= N - 3` and sign `(-1)^m`.
- `Tw = N mu / (2 pi)`, `Wr` is the Gauss writhe and `SL = Tw + Wr`, so that
  `2 SL` counts half-twists.
- `constraints.Constraints` is the one constraint map (equations, exact
  Jacobian, constant Hessian, projection); do not write residuals or Jacobians
  elsewhere.

## Notebooks

- `%matplotlib widget` for 3D interactivity.

## Build, Test, and Development Commands

- Use the conda env `/opt/homebrew/Caskroom/miniforge/base/envs/py313/bin/python`.
- `pip install -e ".[dev]"` installs the package with the lint and test
  extras; `".[cad]"` adds build123d.
- `pytest` runs the suite; `pytest -m "not cad"` skips the build123d tests.
  `node web/test_*.js` runs the Studio checks.

## Coding Style & Naming Conventions

- Follow PEP 8 with 88-character lines; `ruff format` is the source of truth.
- Use British spelling in names, docstrings and messages (`minimise`,
  `centre`).
- Require type hints, preferring `numpy.typing.NDArray` for arrays, and
  describe mathematical objects clearly in docstrings.

## Legacy port

The Maple, Mathematica and MATLAB code is ported except `coulomb_energy` and
`anim_ddX`.
