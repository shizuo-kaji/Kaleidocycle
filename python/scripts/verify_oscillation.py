"""Verify saved existence/sign certificates using only Python's standard library.

No floating-point step enters an acceptance decision. This script does
not run Newton or regenerate the certificate.
"""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), Q(0))


def constraints_and_jacobian(point, n, sigma):
    b = [point[3 * i : 3 * i + 3] for i in range(n)]
    c = point[-1]
    values = [Q(0) for _ in range(2 * n + 3)]
    jac = [[Q(0) for _ in range(3 * n + 1)] for _ in range(2 * n + 3)]
    for i in range(n):
        j = (i + 1) % n
        sg = sigma if i == n - 1 else 1
        values[i] = dot(b[i], b[i]) - 1
        values[n + i] = sg * dot(b[i], b[j]) - c
        area = cross(b[i], b[j])
        for k in range(3):
            values[2 * n + k] += sg * area[k]
        for a in range(3):
            jac[i][3 * i + a] = 2 * b[i][a]
            jac[n + i][3 * i + a] += sg * b[j][a]
            jac[n + i][3 * j + a] += sg * b[i][a]
            unit = [Q(0), Q(0), Q(0)]
            unit[a] = Q(1)
            left, right = cross(unit, b[j]), cross(b[i], unit)
            for k in range(3):
                jac[2 * n + k][3 * i + a] += sg * left[k]
                jac[2 * n + k][3 * j + a] += sg * right[k]
        jac[n + i][-1] = Q(-1)
    return values, jac


def verify(path):
    if not __debug__:
        raise RuntimeError("Run without -O to enable the certificate checks.")
    raw = json.loads(path.read_text())
    s = raw["summary"]
    n, sg = s["n"], s["sigma"]
    chosen = s["dependent_columns"]
    p = list(map(Q, raw["point"]))
    inverse = [list(map(Q, row)) for row in raw["approximate_inverse"]]
    rows = 2 * n + 3
    assert sg in [-1, 1] and len(p) == 3 * n + 1
    assert len(chosen) == rows and len(set(chosen)) == rows
    assert all(0 <= j < len(p) for j in chosen)
    assert len(inverse) == rows and all(len(row) == rows for row in inverse)
    f, full_jac = constraints_and_jacobian(p, n, sg)
    jac = [[row[j] for j in chosen] for row in full_jac]
    delta = max(abs(dot(row, f)) for row in inverse)
    residual = max(
        sum(
            (
                abs(
                    Q(i == j)
                    - sum((inverse[i][k] * jac[k][j] for k in range(rows)), Q(0))
                )
                for j in range(rows)
            ),
            Q(0),
        )
        for i in range(rows)
    )
    anorm = max(sum(map(abs, row), Q(0)) for row in inverse)
    radius = Q(s["radius"])
    assert radius > 0
    lipschitz = 4 * n
    q = residual + anorm * lipschitz * radius
    assert residual < Q(1, 10**70)
    assert delta < Q(1, 10**80)
    assert anorm < Q(s["inverse_norm_upper_integer"])
    assert q < Q(1, 2)
    assert delta + q * radius < radius
    assert all(abs(x) <= 1 for x in p[:-1])
    assert abs(p[-1]) + radius < 1
    if s["name"] == "anti_n11_m1_acute":
        assert p[-1] - radius > 0
    b = [p[3 * i : 3 * i + 3] for i in range(n)]
    det = []
    den = []
    for i in range(n):
        prev = [(sg if i == 0 else 1) * x for x in b[(i - 1) % n]]
        nxt = [(sg if i == n - 1 else 1) * x for x in b[(i + 1) % n]]
        det.append(dot(prev, cross(b[i], nxt)))
        den.append(1 - dot(prev, nxt))
    det_error = 18 * (1 + radius) ** 2 * radius
    den_error = 6 * (1 + radius) * radius
    assert min(map(abs, det)) > det_error
    assert min(den) > den_error
    signs = [1 if d > 0 else -1 for d in det]
    m = sum(
        signs[i] * signs[(i + 1) % n] * (sg if i == n - 1 else 1) < 0 for i in range(n)
    )
    assert signs == s["curvature_signs"] and m == s["m"]
    print(
        f"VERIFIED {path.name}: N={n}, sigma={sg}, m={m}; existence, regularity, "
        "and all curvature signs certified by exact rational arithmetic."
    )
    return True


if __name__ == "__main__":
    paths = [Path(x) for x in sys.argv[1:]] or [
        Path(__file__).resolve().parents[1]
        / "data/counterexamples/oscillation_k11_acute.json"
    ]
    if not paths:
        raise SystemExit("No certificates supplied or found.")
    for path in paths:
        verify(path)
