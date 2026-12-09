"""Rational certificates for closed ribbons with one or two half twists.

The supplied certificates use Python's standard library. For other candidates
without a specified minor, SciPy's pivoted QR can select one. All assertions
that certify existence and topology use fractions.Fraction.
"""

import argparse
import json
from fractions import Fraction as Q
from pathlib import Path


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def inverse(a):
    n = len(a)
    rows = [row[:] + [Q(i == j) for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        pivot = next(i for i in range(col, n) if rows[i][col])
        rows[col], rows[pivot] = rows[pivot], rows[col]
        factor = rows[col][col]
        rows[col] = [x / factor for x in rows[col]]
        for i in range(n):
            if i != col and rows[i][col]:
                factor = rows[i][col]
                rows[i] = [
                    x - factor * y for x, y in zip(rows[i], rows[col], strict=True)
                ]
    assert all(rows[i][j] == (i == j) for i in range(n) for j in range(n))
    return [row[n:] for row in rows]


def constraints(b, c, orientation=-1):
    n = len(b)
    f = [Q(0)] * (2 * n + 3)
    jac = [[Q(0)] * (3 * n + 1) for _ in f]
    for i in range(n):
        j, sign = (i + 1, 1) if i + 1 < n else (0, orientation)
        f[i] = dot(b[i], b[i]) - 1
        f[n + i] = sign * dot(b[i], b[j]) - c
        for k in range(3):
            jac[i][3 * i + k] += 2 * b[i][k]
            jac[n + i][3 * i + k] += sign * b[j][k]
            jac[n + i][3 * j + k] += sign * b[i][k]
        jac[n + i][-1] = -1
        for k, (p, q) in enumerate([(1, 2), (2, 0), (0, 1)]):
            row = 2 * n + k
            f[row] += sign * (b[i][p] * b[j][q] - b[i][q] * b[j][p])
            jac[row][3 * i + p] += sign * b[j][q]
            jac[row][3 * j + q] += sign * b[i][p]
            jac[row][3 * i + q] -= sign * b[j][p]
            jac[row][3 * j + p] -= sign * b[i][q]
    return f, jac


def separation(a, b):
    """Certified L-infinity gap using a rational separating normal.

    For skew segment lines, their cross product is perpendicular to both;
    projections of all points on each segment therefore coincide.
    """
    normal = cross(sub(a[1], a[0]), sub(b[1], b[0]))
    assert any(normal), "Parallel pair requires a different separating normal"
    return abs(dot(normal, sub(b[0], a[0]))) / sum(map(abs, normal))


def self_separation(p):
    n = len(p) - 1
    return min(
        separation(p[i : i + 2], p[j : j + 2])
        for i in range(n)
        for j in range(i + 2, n)
        if (i, j) != (0, n - 1)
    )


def projected_crossing(p, q, r, s, direction):
    da, db, d = sub(q, p), sub(s, r), sub(r, p)
    det = dot(cross(da, db), direction)
    assert det, "Choose a generic projection"
    t = dot(cross(d, db), direction) / det
    u = dot(cross(d, da), direction) / det
    assert t not in (0, 1) and u not in (0, 1)
    if 0 < t < 1 and 0 < u < 1:
        height = dot(
            [t * x - u * y - z for x, y, z in zip(da, db, d, strict=True)], direction
        )
        assert height
        return t, u, 1 if det * height > 0 else -1
    return None


def projected_link(a, b):
    """Exact crossing count for projection along the positive z-axis."""
    total = 0
    for p, q in zip(a[:-1], a[1:], strict=True):
        for r, s in zip(b[:-1], b[1:], strict=True):
            hit = projected_crossing(p, q, r, s, (0, 0, 1))
            if hit:
                total += hit[2]
    return Q(total, 2)


def check_unknot(vertices, direction):
    """Reduce a generic diagram of the rational centre by Reidemeister I."""
    edges = list(zip(vertices[:-1], vertices[1:], strict=True))
    n = len(edges)
    visits = {}
    for i, (p, q) in enumerate(edges):
        next_edge = sub(edges[(i + 1) % n][1], q)
        assert dot(cross(sub(q, p), next_edge), direction)
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            hit = projected_crossing(p, q, *edges[j], direction)
            if hit:
                t, u, _ = hit
                assert i + t not in visits and j + u not in visits  # no triple point
                visits[i + t] = visits[j + u] = (i, j)
    word = [visits[t] for t in sorted(visits)]
    initial_word = word.copy()
    while word:
        for k, label in enumerate(word):
            if label == word[(k + 1) % len(word)]:
                word = [item for item in word if item != label]
                break
        else:
            raise AssertionError("Diagram did not reduce by Reidemeister I")
    return initial_word


def check_adjacent_vertices(p, movement, lower_bound=0):
    edges = [sub(b, a) for a, b in zip(p[:-1], p[1:], strict=True)]
    for a, b in zip(edges, edges[1:] + edges[:1], strict=True):
        size = max(map(abs, a + b))
        assert (
            max(map(abs, cross(a, b)))
            > lower_bound + 8 * size * movement + 8 * movement**2
        )


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the certificate checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "candidate",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data/counterexamples/half_twist_k9_anti.json",
    )
    parser.add_argument("--acute", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.candidate.read_text(), parse_float=Q)
    n = data["n"]
    b = data["hinges"][:-1]
    orientation = data.get("orientation", -1)
    assert orientation in (-1, 1) and len(b) == n
    assert data["hinges"][-1] == [orientation * x for x in b[0]]
    # Fix the torsion cosine throughout the Newton box.
    c = data.get("cosine")
    if c is None:
        c = sum(dot(a, d) for a, d in zip(b, data["hinges"][1:], strict=True)) / n
    f, jac = constraints(b, c, orientation)
    m = len(f)
    if "fixed_coordinates" in data:
        frozen = set(data["fixed_coordinates"])
        selected = [i for i in range(3 * n) if i not in frozen]
        assert len(selected) == m
    else:
        from scipy.linalg import qr

        _, _, pivots = qr([[float(x) for x in row[:-1]] for row in jac], pivoting=True)
        selected = list(map(int, pivots[:m]))
    a = [[row[j] for j in selected] for row in jac]
    inv = inverse(a)
    beta = max(sum(map(abs, row)) for row in inv)
    eta = max(abs(dot(row, f)) for row in inv)
    assert eta > 0
    radius = Q(1)
    while radius / 10 >= 2 * eta:
        radius /= 10

    # Each constraint is quadratic. In the infinity norm, its Hessian's
    # absolute coefficient sum is at most 6 (norm/dot) or 4*n (closure).
    # The same bound holds after freezing the unselected coordinates.
    lipschitz = max(6, 4 * n)
    contraction = beta * lipschitz * radius
    assert contraction < 1
    assert eta + beta * lipschitz * radius**2 / 2 < radius
    assert -1 < c < 1
    if args.acute:
        assert c > 0, "The specified torsion must be acute"
    # Thus x -> x - inv F(x) is a contraction of this closed rational box
    # into itself. Its fixed point gives an EXACT closed constant-torsion cycle.

    vertices = [[Q(0), Q(0), Q(0)]]
    for i in range(n - 1):
        vertices.append(
            [x + y for x, y in zip(vertices[-1], cross(b[i], b[i + 1]), strict=True)]
        )
    vertices.append(vertices[0])
    epsilon = Q(1, 100000)
    sides = [1] if orientation == 1 else [1, -1]
    boundary = [
        [p[k] + sign * epsilon * h[k] for k in range(3)]
        for sign in sides
        for p, h in zip(vertices[:-1], b, strict=True)
    ]
    boundary.append(boundary[0])

    # Starting coordinate magnitudes are < 1. Each cross product component
    # moves by <= 4*r+2*r^2, so this bounds every centre/boundary vertex.
    assert max(abs(x) for row in b for x in row) < 1
    movement = n * (4 * radius + 2 * radius**2) + epsilon * radius
    gap_centre = self_separation(vertices)
    gap_boundary = self_separation(boundary)
    gap_between = min(
        separation(a, d)
        for a in zip(vertices[:-1], vertices[1:], strict=True)
        for d in zip(boundary[:-1], boundary[1:], strict=True)
    )
    assert min(gap_centre, gap_boundary, gap_between) > 2 * movement
    # At the exact root, non-neighbours stay disjoint for all widths <= epsilon.
    # On its own edge the offset has a strictly positive component along
    # b_i+b_(i+1), up to the fixed choice of side. On an adjacent edge at
    # fraction t from the joint, the joint-normal component is proportional
    # to 1-t+t*c. If it vanishes, c <= 0 and t >= 1/2. For centre edges
    # a,d the resulting distance test is |a x (t*d)|_inf > 2*epsilon,
    # since |a|_inf <= 1 and the offset vector has norm at most epsilon.
    assert gap_centre > epsilon + 2 * movement
    check_adjacent_vertices(vertices, movement, 4 * epsilon if c <= 0 else 0)
    check_adjacent_vertices(boundary, movement)
    linking = projected_link(vertices, boundary)
    assert linking == 1
    # The same fixed separating planes remain valid during the homotopy
    # from the rational polygons to the exact solution. Linking stays 1.

    output = {
        "n": n,
        "orientation": orientation,
        "selected_coordinates": selected,
        "torsion_cosine": str(c),
        "cosine_approx": float(c),
        "certified_radius": str(radius),
        "inverse_norm_bound_approx": float(beta),
        "newton_correction_bound_approx": float(eta),
        "contraction_bound_approx": float(contraction),
        "vertex_movement_bound_approx": float(movement),
        "centre_separation_bound_approx": float(gap_centre),
        "boundary_separation_bound_approx": float(gap_boundary),
        "centre_boundary_separation_bound_approx": float(gap_between),
        "boundary_offset_in_unscaled_coordinates": str(epsilon),
        "exact_boundary_linking": int(linking),
        "package_self_linking": str(linking / len(sides)),
        # Central inversion changes the sign in the paper's convention.
        "paper_self_linking": str(-linking / len(sides)),
    }
    if "unknot_projection" in data:
        output["unknot_gauss_word_edge_pairs"] = check_unknot(
            vertices, data["unknot_projection"]
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
