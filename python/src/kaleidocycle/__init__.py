"""Kaleidocycles: closed chains of tetrahedra and their integrable motions.

The public names are loaded on first use from the submodules listed in
``_EXPORTS``, so that importing one submodule does not import the others.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

_EXPORTS: dict[str, tuple[str, ...]] = {
    "animation": ("Motion",),
    "cad": (
        "TwistedPlateConfig",
        "build_hinge_pin",
        "build_kaleidocycle_assembly",
        "build_print_plate",
        "build_twisted_plate",
        "build_twisted_plate_parts",
        "export_kaleidocycle",
        "export_print_plate",
        "export_shape",
        "export_twisted_plate",
        "twisted_plate_from_kaleidocycle",
    ),
    "cad_check": (
        "ClearanceError",
        "ClearanceIssue",
        "ClearanceReport",
        "ClearanceWarning",
        "check_hinge_fit",
        "check_kaleidocycle_clearance",
        "trace_kaleidocycle_motion",
    ),
    "constraints": (
        "Constraints",
        "is_regular",
        "monodromy_sign",
    ),
    "elliptic": (
        "CriticalCircle",
        "EllipticFamily",
        "TorsionHessian",
        "branch_continuum_constants",
        "closed_elliptic_family",
        "closing_angle_curve",
        "closing_moduli",
        "continuum_closing_density",
        "continuum_constants",
        "critical_circle",
        "critical_circles",
        "elliptic_family",
        "jacobi_zeta",
        "planar_modulus",
        "principal_family",
        "right_angle_family",
        "torsion_hessian",
        "torsion_limit_modulus",
    ),
    "examples": (
        "acute_eleven_binormals",
        "nine_hinge_binormals",
        "torus_knot_binormals",
    ),
    "geometry": (
        "Kaleidocycle",
        "binormals_to_tangents",
        "binormals_to_vertices",
        "self_linking",
        "tangents_to_vertices",
        "torsion_cosines",
        "twist",
        "vertices_to_binormals",
        "writhe",
    ),
    "holonomy": (
        "closing_defect",
        "closing_defect_derivatives",
        "closing_defect_field",
        "closing_defect_gradient",
        "closing_order",
        "generating_lax_vector",
        "generating_lift",
        "holonomy_axis",
        "twisted_holonomy",
        "vector_area",
        "vector_area_velocity",
    ),
    "integrable": (
        "FramedPolygon",
        "IntegrableEvolution",
        "LiftCoefficients",
        "SpectralCurveDiagnostics",
        "cayley_curvatures",
        "curvature_angles",
        "curvature_weights",
        "first_hamiltonian",
        "framed_polygon_from_binormals",
        "hierarchy_field",
        "hierarchy_hamiltonian_gradients",
        "hierarchy_hamiltonians",
        "hierarchy_orbit_jacobian",
        "hierarchy_scalar_data",
        "integrate_curvature_flow",
        "lift_coefficients",
        "lifted_velocities",
        "negative_hierarchy_hamiltonians",
        "poisson_bracket",
        "poisson_operator",
        "reconstruct_framed_polygon",
        "recursion_operator",
        "rotation_1",
        "rotation_3",
        "scalar_lax_vector",
        "second_hamiltonian",
        "sine_gordon_potential",
        "spectral_curve_diagnostics",
        "spectral_integral_gradients",
        "spectral_integrals",
        "twisted_shift",
        "twisted_trace_polynomial",
    ),
    "io": (
        "export_csv",
        "export_json",
        "import_csv",
        "import_json",
    ),
    "line_complex": (
        "LineComplex",
        "critical_wrench",
        "height_vector",
        "hinge_line_complex",
        "hinge_plucker_matrix",
        "kinematic_residuals",
        "kirchhoff_constant",
    ),
    "report": ("format_report",),
    "rigidity": (
        "Mobility",
        "follow",
        "mobility",
    ),
    "samples": (
        "build_web_sample_fallback",
        "bundled_data_directory",
        "default_sample_directory",
        "export_sample",
        "load_sample",
        "sample_catalogue",
        "sample_path",
        "sample_shape_score",
        "select_presentable_generic",
        "write_sample_catalogue",
    ),
    "solvers": (
        "Minimum",
        "OBJECTIVES",
        "Stationarity",
        "critical_point",
        "default_objective",
        "minimise",
        "search",
        "stationarity",
    ),
    "stationary": (
        "ChainAxis",
        "Stationary",
        "quadratic_inertia",
    ),
    "transform": (
        "mirror",
        "reverse",
    ),
    "visualization": (
        "KINDS",
        "animate",
        "paper_model",
        "plot",
    ),
}

_ORIGIN = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = sorted(_ORIGIN) + ["__version__"]

try:
    __version__ = _version("kaleidocycle")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0+unknown"


def __getattr__(name: str):
    module = _ORIGIN.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_ORIGIN))
