/* Curvature-coordinate kaleidocycle model. No modules or network APIs. */
(function initialiseKaleidocycle(global) {
  "use strict";

  const EPSILON = 1e-12;
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const subtract = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale = (a, value) => [a[0] * value, a[1] * value, a[2] * value];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const norm = (a) => Math.hypot(...a);

  function normalise(a) {
    const length = norm(a);
    if (!Number.isFinite(length) || length < EPSILON) {
      throw new Error("Expected a non-zero finite vector.");
    }
    return scale(a, 1 / length);
  }

  function segmentDistance(a, b, c, d) {
    const edgeA = subtract(b, a);
    const edgeB = subtract(d, c);
    const delta = subtract(a, c);
    const aa = dot(edgeA, edgeA);
    const bb = dot(edgeB, edgeB);
    const ab = dot(edgeA, edgeB);
    const ar = dot(edgeA, delta);
    const br = dot(edgeB, delta);
    const clamp = (value) => Math.max(0, Math.min(1, value));
    const candidates = [];
    for (const u of [0, 1]) candidates.push([u, clamp((br + u * ab) / bb)]);
    for (const v of [0, 1]) candidates.push([clamp((v * ab - ar) / aa), v]);
    // Cross products retain the angle of nearly parallel, intersecting edges.
    const normal = cross(edgeA, edgeB);
    const determinant = dot(normal, normal);
    if (determinant > 0) {
      const u = dot(cross(edgeB, delta), normal) / determinant;
      const v = dot(cross(edgeA, delta), normal) / determinant;
      if (u >= 0 && u <= 1 && v >= 0 && v <= 1) candidates.push([u, v]);
    }
    return Math.min(...candidates.map(([u, v]) =>
      norm(subtract(add(delta, scale(edgeA, u)), scale(edgeB, v))),
    ));
  }

  /** Initial display width and conservative clearance bound, in centre-line units. */
  function ribbonHalfWidths(vertices, torsionAngle) {
    const points = vertices.slice(0, -1); // The last vertex repeats the first.
    const n = points.length;
    const edges = points.map((p, i) => subtract(vertices[i + 1], p));
    const lengths = edges.map(norm);
    if (!n || lengths.some((length) => !(length > 0 && Number.isFinite(length)))) {
      return { display: 0, clearance: 0 };
    }
    const tangents = edges.map((edge, i) => scale(edge, 1 / lengths[i]));
    const twist = Math.abs(torsionAngle);
    const localRoom = new Array(n).fill(Infinity);
    const nonlocalSeparation = Math.max(3, Math.ceil(n / 12));
    let clearance = Infinity;
    for (let i = 0; i < n; i += 1) {
      const prev = (i + n - 1) % n;
      const bisector = norm(add(tangents[prev], tangents[i]));
      const bend = norm(subtract(tangents[prev], tangents[i]));
      if (bisector === 0 || (bend > 0 && twist > 0)) {
        // The separating plane at a hinge bounds w by L cot(turn / 2) / |μ|.
        const foldRoom = bisector === 0 ? 0 : Math.min(lengths[prev], lengths[i]) * bisector / (bend * twist);
        clearance = Math.min(clearance, foldRoom);
        localRoom[prev] = Math.min(localRoom[prev], foldRoom);
        localRoom[i] = Math.min(localRoom[i], foldRoom);
      }
      for (let j = i + 2; j < n; j += 1) {
        const separation = Math.min(j - i, n - (j - i));
        if (separation === 1) continue;
        const distance = segmentDistance(vertices[i], vertices[i + 1], vertices[j], vertices[j + 1]);
        const room = distance <= 64 * Number.EPSILON * Math.max(lengths[i], lengths[j]) ? 0 : distance / 2;
        clearance = Math.min(clearance, room);
        // Nearby edges along one smooth strand do not set its apparent thickness.
        if (separation >= nonlocalSeparation) {
          localRoom[i] = Math.min(localRoom[i], room);
          localRoom[j] = Math.min(localRoom[j], room);
        }
      }
    }
    const centre = scale(points.reduce(add, [0, 0, 0]), 1 / n);
    const radius = Math.max(...points.map((p) => norm(subtract(p, centre))));
    const edgeLength = lengths.reduce((sum, length) => sum + length, 0) / n;
    localRoom.sort((a, b) => a - b);
    // A lower quantile keeps crowded strands distinct without allowing one
    // crossing to collapse the whole ribbon. The floor keeps contacts visible.
    const typicalRoom = localRoom[Math.floor(0.35 * (n - 1))];
    const target = Math.min(0.23 * radius, 1.15 * edgeLength);
    const visibleFloor = Math.max(0.060 * edgeLength, 0.022 * radius);
    const display = Math.min(target, Math.max(visibleFloor, 0.75 * typicalRoom));
    return { display, clearance: 0.75 * clearance };
  }

  function knotDisplayHalfWidth(vertices, torsionAngle) {
    return ribbonHalfWidths(vertices, torsionAngle).clearance;
  }

  function gaussWrithe(vertices, contactTolerance = 1e-10) {
    // Same solid-angle convention as collisions.gauss_writhe in the notebook.
    // The terminal vertex is repeated; tolerate small closure drift in the UI.
    const n = vertices.length - 1;
    if (n < 3 || vertices.some((point) => point.some((x) => !Number.isFinite(x)))) {
      return NaN;
    }
    if (norm(subtract(vertices[n], vertices[0])) > 1e-6) return NaN;
    for (let i = 0; i < n; i += 1) {
      if (norm(subtract(vertices[i + 1], vertices[i])) < EPSILON) return NaN;
    }
    const solidAngle = (a, b, c) => {
      const u = normalise(a);
      const v = normalise(b);
      const w = normalise(c);
      return 2 * Math.atan2(
        dot(u, cross(v, w)), 1 + dot(u, v) + dot(v, w) + dot(w, u),
      );
    };
    let total = 0;
    for (let i = 0; i < n; i += 1) {
      for (let j = i + 2; j < n; j += 1) {
        if (i === 0 && j === n - 1) continue;
        const distance = segmentDistance(
          vertices[i], vertices[i + 1], vertices[j], vertices[j + 1],
        );
        if (distance <= contactTolerance) {
          return NaN;
        }
        const a = subtract(vertices[i], vertices[j]);
        const b = subtract(vertices[i + 1], vertices[j]);
        const c = subtract(vertices[i + 1], vertices[j + 1]);
        const d = subtract(vertices[i], vertices[j + 1]);
        const angle = solidAngle(a, b, c) + solidAngle(a, c, d);
        const period = 4 * Math.PI;
        const wrapped =
          ((angle + 2 * Math.PI) % period + period) % period - 2 * Math.PI;
        total -= wrapped / (2 * Math.PI);
      }
    }
    return total;
  }

  function matrixMultiply(a, b) {
    const result = new Array(9).fill(0);
    for (let row = 0; row < 3; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        for (let index = 0; index < 3; index += 1) {
          result[3 * row + column] +=
            a[3 * row + index] * b[3 * index + column];
        }
      }
    }
    return result;
  }

  const transpose = (a) => [
    a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8],
  ];
  const matrixColumn = (a, column) => [a[column], a[3 + column], a[6 + column]];
  const matrixVector3 = (a, v) => [0, 3, 6].map((i) =>
    a[i] * v[0] + a[i + 1] * v[1] + a[i + 2] * v[2]);

  function rotation1(angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [1, 0, 0, 0, c, -s, 0, s, c];
  }

  function rotation3(angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [c, -s, 0, s, c, 0, 0, 0, 1];
  }

  function twistedShift(values, offset, sign = 1) {
    const length = values.length;
    return values.map((_, index) => {
      const extendedIndex = index + offset;
      const quotient = Math.floor(extendedIndex / length);
      const remainder = ((extendedIndex % length) + length) % length;
      const factor = sign === -1 && Math.abs(quotient % 2) === 1 ? -1 : 1;
      return factor * values[remainder];
    });
  }

  const curvatureAngles = (curvatures) =>
    curvatures.map((value) => 2 * Math.atan(value / 2));
  const curvatureWeights = (curvatures) =>
    curvatures.map((value) => 1 + (value * value) / 4);
  const vectorNorm = (values) => Math.hypot(...values);

  function clampVector(values, maximumNorm) {
    const length = vectorNorm(values);
    if (length <= maximumNorm || length < EPSILON) return values;
    return values.map((value) => (value * maximumNorm) / length);
  }

  function solveLinear(matrix, rightHandSide) {
    const size = rightHandSide.length;
    const augmented = matrix.map((row, index) => [...row, rightHandSide[index]]);
    for (let column = 0; column < size; column += 1) {
      let pivot = column;
      for (let row = column + 1; row < size; row += 1) {
        if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) {
          pivot = row;
        }
      }
      if (Math.abs(augmented[pivot][column]) < 1e-14) return null;
      [augmented[column], augmented[pivot]] = [augmented[pivot], augmented[column]];
      const divisor = augmented[column][column];
      for (let index = column; index <= size; index += 1) {
        augmented[column][index] /= divisor;
      }
      for (let row = 0; row < size; row += 1) {
        if (row === column) continue;
        const factor = augmented[row][column];
        for (let index = column; index <= size; index += 1) {
          augmented[row][index] -= factor * augmented[column][index];
        }
      }
    }
    return augmented.map((row) => row[size]);
  }

  const transposeRectangular = (matrix) =>
    matrix[0].map((_, column) => matrix.map((row) => row[column]));

  function multiplyRectangular(a, b) {
    const result = Array.from({ length: a.length }, () =>
      new Array(b[0].length).fill(0),
    );
    for (let row = 0; row < a.length; row += 1) {
      for (let index = 0; index < b.length; index += 1) {
        for (let column = 0; column < b[0].length; column += 1) {
          result[row][column] += a[row][index] * b[index][column];
        }
      }
    }
    return result;
  }

  const matrixVector = (matrix, vector) =>
    matrix.map((row) =>
      row.reduce((sum, value, index) => sum + value * vector[index], 0),
    );
  const addDiagonal = (matrix, value) =>
    matrix.map((row, rowIndex) =>
      row.map((entry, columnIndex) =>
        rowIndex === columnIndex ? entry + value : entry,
      ),
    );

  function leastNormCorrection(jacobian, residual, damping = 1e-10) {
    const transposeJacobian = transposeRectangular(jacobian);
    const gram = addDiagonal(
      multiplyRectangular(jacobian, transposeJacobian),
      damping,
    );
    const multiplier = solveLinear(gram, residual);
    if (multiplier === null) return new Array(jacobian[0].length).fill(0);
    return matrixVector(transposeJacobian, multiplier).map((value) => -value);
  }

  const matrix2Multiply = (a, b) => [
    a[0] * b[0] + a[1] * b[2],
    a[0] * b[1] + a[1] * b[3],
    a[2] * b[0] + a[3] * b[2],
    a[2] * b[1] + a[3] * b[3],
  ];
  const matrix2Add = (a, b) => a.map((value, index) => value + b[index]);
  const matrix2Scale = (a, value) => a.map((entry) => entry * value);

  function binomial(n, k) {
    if (k < 0 || k > n) return 0;
    const reflected = Math.min(k, n - k);
    let value = 1;
    for (let index = 1; index <= reflected; index += 1) {
      value = (value * (n - reflected + index)) / index;
    }
    return value;
  }

  function spectralIntegralGradients(curvatures, count, sign) {
    const n = curvatures.length;
    let coefficients = Array.from({ length: count }, (_, degree) =>
      degree === 0 ? [1, 0, 0, 1] : [0, 0, 0, 0],
    );
    let gradients = Array.from({ length: count }, () =>
      Array.from({ length: n }, () => [0, 0, 0, 0]),
    );

    curvatures.forEach((curvature, site) => {
      const z = curvature / 2;
      const weight = 1 + z * z;
      const factorScale = weight ** -0.5;
      const scaleGradient = -curvature / (4 * weight ** 1.5);
      const factor0Base = [1, 0, -z, 0];
      const factor1Base = [0, z, 0, 1];
      const factor0 = matrix2Scale(factor0Base, factorScale);
      const factor1 = matrix2Scale(factor1Base, factorScale);
      const factor0Gradient = matrix2Add(
        matrix2Scale(factor0Base, scaleGradient),
        matrix2Scale([0, 0, -0.5, 0], factorScale),
      );
      const factor1Gradient = matrix2Add(
        matrix2Scale(factor1Base, scaleGradient),
        matrix2Scale([0, 0.5, 0, 0], factorScale),
      );
      const updated = Array.from({ length: count }, () => [0, 0, 0, 0]);
      const updatedGradients = Array.from({ length: count }, () =>
        Array.from({ length: n }, () => [0, 0, 0, 0]),
      );

      for (let degree = 0; degree < count; degree += 1) {
        updated[degree] = matrix2Multiply(factor0, coefficients[degree]);
        for (let variable = 0; variable < n; variable += 1) {
          updatedGradients[degree][variable] = matrix2Multiply(
            factor0,
            gradients[degree][variable],
          );
        }
        updatedGradients[degree][site] = matrix2Add(
          updatedGradients[degree][site],
          matrix2Multiply(factor0Gradient, coefficients[degree]),
        );
        if (degree > 0) {
          updated[degree] = matrix2Add(
            updated[degree],
            matrix2Multiply(factor1, coefficients[degree - 1]),
          );
          for (let variable = 0; variable < n; variable += 1) {
            updatedGradients[degree][variable] = matrix2Add(
              updatedGradients[degree][variable],
              matrix2Multiply(factor1, gradients[degree - 1][variable]),
            );
          }
          updatedGradients[degree][site] = matrix2Add(
            updatedGradients[degree][site],
            matrix2Multiply(factor1Gradient, coefficients[degree - 1]),
          );
        }
      }
      coefficients = updated;
      gradients = updatedGradients;
    });

    const trace = coefficients.map((entry) => entry[0] + sign * entry[3]);
    const traceGradient = gradients.map((degree) =>
      degree.map((entry) => entry[0] + sign * entry[3]),
    );
    const multiplier = new Array(count).fill(0);
    const multiplierGradient = Array.from({ length: count }, () =>
      new Array(n).fill(0),
    );
    multiplier[0] = trace[0];
    multiplierGradient[0] = [...traceGradient[0]];
    for (let degree = 1; degree < count; degree += 1) {
      let remainder = 0;
      const remainderGradient = new Array(n).fill(0);
      for (let index = 1; index < degree; index += 1) {
        const left = multiplier[index] - trace[index];
        const right = multiplier[degree - index];
        remainder += left * right;
        for (let variable = 0; variable < n; variable += 1) {
          const leftGradient =
            multiplierGradient[index][variable] - traceGradient[index][variable];
          remainderGradient[variable] +=
            leftGradient * right +
            left * multiplierGradient[degree - index][variable];
        }
      }
      if (degree === n) remainder += sign;
      multiplier[degree] = trace[degree] - remainder / multiplier[0];
      for (let variable = 0; variable < n; variable += 1) {
        multiplierGradient[degree][variable] =
          traceGradient[degree][variable] -
          remainderGradient[variable] / multiplier[0] +
          (remainder * multiplierGradient[0][variable]) / multiplier[0] ** 2;
      }
    }

    const logarithm = new Array(count).fill(0);
    const logarithmGradient = Array.from({ length: count }, () =>
      new Array(n).fill(0),
    );
    logarithm[0] = Math.log(multiplier[0]);
    logarithmGradient[0] = multiplierGradient[0].map(
      (value) => value / multiplier[0],
    );
    for (let degree = 1; degree < count; degree += 1) {
      let numerator = degree * multiplier[degree];
      const numeratorGradient = multiplierGradient[degree].map(
        (value) => degree * value,
      );
      for (let index = 1; index < degree; index += 1) {
        numerator -= index * logarithm[index] * multiplier[degree - index];
        for (let variable = 0; variable < n; variable += 1) {
          numeratorGradient[variable] -=
            index *
            (logarithmGradient[index][variable] * multiplier[degree - index] +
              logarithm[index] * multiplierGradient[degree - index][variable]);
        }
      }
      const denominator = degree * multiplier[0];
      logarithm[degree] = numerator / denominator;
      for (let variable = 0; variable < n; variable += 1) {
        logarithmGradient[degree][variable] =
          (numeratorGradient[variable] * denominator -
            numerator * degree * multiplierGradient[0][variable]) /
          denominator ** 2;
      }
    }
    return logarithmGradient.map((gradient) =>
      gradient.map((value) => -2 * value),
    );
  }

  function hierarchyWeights(order) {
    const power = order - 1;
    const weights = new Array(order).fill(0);
    const stop = power === 0 ? 0 : Math.floor((power - 1) / 2) + 1;
    for (let index = 0; index < stop; index += 1) {
      weights[power - 2 * index] += binomial(power, index);
    }
    if (power % 2 === 0) weights[0] += binomial(power, power / 2);
    return weights;
  }

  function poissonOperator(curvatures, covector, sign) {
    const weights = curvatureWeights(curvatures);
    const weighted = weights.map((value, index) => value * covector[index]);
    const forward = twistedShift(weighted, 1, sign);
    const backward = twistedShift(weighted, -1, sign);
    return weights.map(
      (value, index) => value * (forward[index] - backward[index]),
    );
  }

  function hierarchyField(curvatures, order, sign) {
    const weights = curvatureWeights(curvatures);
    if (order === 1) {
      const forward = twistedShift(curvatures, 1, sign);
      const backward = twistedShift(curvatures, -1, sign);
      return weights.map(
        (value, index) => 0.5 * value * (forward[index] - backward[index]),
      );
    }
    if (order === 2) {
      const weightsForward = twistedShift(weights, 1, 1);
      const weightsBackward = twistedShift(weights, -1, 1);
      const plusTwo = twistedShift(curvatures, 2, sign);
      const minusTwo = twistedShift(curvatures, -2, sign);
      return weights.map(
        (value, index) =>
          0.5 * value *
          (weightsForward[index] * (curvatures[index] + plusTwo[index]) -
            weightsBackward[index] * (minusTwo[index] + curvatures[index])),
      );
    }
    const integralGradients = spectralIntegralGradients(curvatures, order, sign);
    const coefficients = hierarchyWeights(order);
    const gradient = new Array(curvatures.length).fill(0);
    for (let index = 0; index < order; index += 1) {
      for (let site = 0; site < curvatures.length; site += 1) {
        gradient[site] += coefficients[index] * integralGradients[index][site];
      }
    }
    return poissonOperator(curvatures, gradient, sign);
  }

  function sineGordonPotential(curvatures) {
    const angles = curvatureAngles(curvatures);
    const potential = new Array(curvatures.length);
    potential[0] = 0.5 *
      (angles.slice(1).reduce((sum, value) => sum + value, 0) - angles[0]);
    for (let index = 1; index < potential.length; index += 1) {
      potential[index] = potential[index - 1] - angles[index];
    }
    return potential;
  }

  function antiDifferencePrimitive(values) {
    // f[n+1] - f[n] = values[n], with f[N] = -f[0].
    let next = -0.5 * values.reduce((sum, value) => sum + value, 0);
    return values.map((value) => {
      const current = next;
      next += value;
      return current;
    });
  }

  function negativeHierarchyField(curvatures, order, torsionAngle, sign) {
    if (sign !== -1) {
      throw new Error("The negative hierarchy requires an anti-oriented cycle.");
    }
    const potential = sineGordonPotential(curvatures);
    const sine = potential.map(Math.sin);
    const cosine = potential.map(Math.cos);
    const zero = curvatures.map(() => 0);

    // Expand the transported unit axis in e = 2(1 - cos eta):
    // a_x + i a_y = exp(i u)(d + i h), a_z = sqrt(e) b.
    const d = [curvatures.map(() => 1)];
    const h = [zero];
    const b = [];
    const y = [sine];
    const root = [1]; // Taylor coefficients of sqrt(1 - e/4)
    const rootProduct = (series, degree) => curvatures.map((_, site) => {
      let sum = 0;
      for (let k = 0; k <= degree; k += 1) {
        sum += root[k] * series[degree - k][site];
      }
      return sum;
    });
    let transportOffset = zero;
    for (let degree = 1; degree < order; degree += 1) {
      const previousB = degree === 1 ? zero : b[degree - 2];
      b.push(antiDifferencePrimitive(rootProduct(y, degree - 1).map(
        (value, site) => -value - previousB[site] / 2,
      )));
      transportOffset = rootProduct(b, degree - 1).map(
        (value, site) => value - y[degree - 1][site] / 2,
      );
      h.push(antiDifferencePrimitive(transportOffset.map(
        (value, site) => cosine[site] * value,
      )));
      // The remaining component follows from d² + h² + e b² = 1, d(0) = 1.
      d.push(curvatures.map((_, site) => {
        let sum = 0;
        for (let k = 1; k < degree; k += 1) {
          sum += d[k][site] * d[degree - k][site] + h[k][site] * h[degree - k][site];
        }
        for (let k = 0; k < degree; k += 1) {
          sum += b[k][site] * b[degree - 1 - k][site];
        }
        return -sum / 2;
      }));
      y.push(sine.map(
        (value, site) => value * d[degree][site] + cosine[site] * h[degree][site],
      ));
      root.push(root[degree - 1] * (degree - 1.5) / (4 * degree));
    }
    const axisY = y[order - 1];
    const transported = axisY.map((value, site) => value + transportOffset[site]);
    const previous = twistedShift(transported, -1, -1);
    const factor = -2 * Math.sin(torsionAngle / 2) ** 2;
    return curvatureWeights(curvatures).map(
      (weight, site) => factor * weight * (axisY[site] + previous[site]),
    );
  }

  /**
   * The vector field of the flow X(j) on the curvatures: the mKdV hierarchy
   * for j ≥ 1 and the negative hierarchy for j ≤ −1, where X(−1) is the
   * sine–Gordon flow. The negative flows exist on anti-oriented rings only.
   */
  function flowField(curvatures, torsionAngle, flow, sign) {
    if (!Number.isSafeInteger(flow) || flow === 0) {
      throw new RangeError(`Unknown flow ${flow}: choose a non-zero integer j for X(j).`);
    }
    return flow > 0
      ? hierarchyField(curvatures, flow, sign)
      : negativeHierarchyField(curvatures, -flow, torsionAngle, sign);
  }

  // A step may move each hinge by this much in the variable s = 2 asinh(κ/2),
  // for which 1 + κ²/4 = cosh²(s/2). It is the curvature itself for a gentle
  // bend and 2 log|κ| near a fold, where the curvature and its rate of change
  // are both large while the ring turns slowly.
  const displacementLimit = 0.018;
  const reach = (change, curvatures) => change.reduce(
    (largest, value, i) => Math.max(largest, Math.abs(value) / Math.hypot(1, curvatures[i] / 2)), 0,
  );

  function rk4Trial(from, field, dt, firstStage, checkStageGrowth = false) {
    const stages = [firstStage];
    for (const fraction of [0.5, 0.5, 1]) {
      const slope = stages[stages.length - 1];
      const displacement = Math.abs(dt * fraction) * reach(slope, from);
      if (!(displacement <= displacementLimit)) return { displacement };
      const stage = from.map((x, i) => x + dt * fraction * slope[i]);
      stages.push(field(stage));
    }
    const [k1, k2, k3, k4] = stages;
    if (checkStageGrowth) {
      // On a linear mode y'=λy, the second slope difference is dt*λ/2
      // times the first. Growth here calls for a step-doubling error check,
      // even when k1 is almost zero at a stationary ring.
      const firstChange = Math.max(...k2.map((v, i) => Math.abs(v - k1[i])));
      const secondChange = Math.max(...k3.map((v, i) => Math.abs(v - k2[i])));
      if (secondChange > firstChange) return {};
    }
    const delta = from.map((_, i) =>
      dt * (k1[i] / 6 + k2[i] / 3 + k3[i] / 3 + k4[i] / 6),
    );
    const displacement = reach(delta, from);
    if (!(displacement <= displacementLimit)) return { displacement };
    return { next: from.map((x, i) => x + delta[i]) };
  }

  function adaptiveFlowStep(start, field, step, first) {

    for (let attempt = 0; attempt < 24; attempt += 1) {
      if (step / 2 === 0) break;
      const full = rk4Trial(start, field, step, first);
      const half = full.next && rk4Trial(start, field, step / 2, first);
      const refined = half?.next && rk4Trial(half.next, field, step / 2, field(half.next));
      if (!refined?.next) {
        const displacement = (refined || half || full).displacement;
        // The offending intermediate rate depends on the step itself. Dampen
        // large reductions while permitting many orders of magnitude at once.
        const ratio = Number.isFinite(displacement)
          ? Math.sqrt(displacementLimit / displacement) : 0.01;
        step *= Math.min(0.5, 0.8 * ratio);
        continue;
      }
      let errorRatio = 0;
      for (let i = 0; i < start.length; i += 1) {
        const scale = 1 + Math.max(Math.abs(start[i]), Math.abs(refined.next[i]));
        // The local error of the refined RK4 step is 1/(2^4 - 1) of the difference.
        const localError = Math.abs(full.next[i] - refined.next[i]) / 15;
        errorRatio = Math.max(errorRatio, localError / (1e-11 * scale));
      }
      if (errorRatio <= 1) return { next: refined.next, step };
      step *= Math.min(0.5, 0.8 * errorRatio ** -0.2);
    }
    throw new RangeError("The flow cannot take a reliable step at this precision.");
  }

  const firstHamiltonian = (curvatures) =>
    curvatureWeights(curvatures).reduce(
      (sum, value) => sum + Math.log(value),
      0,
    );
  function secondHamiltonian(curvatures, sign) {
    const forward = twistedShift(curvatures, 1, sign);
    return 0.5 * curvatures.reduce(
      (sum, value, index) => sum + value * forward[index],
      0,
    );
  }

  // Coefficient I₃ of the logarithmic Floquet multiplier, in the local
  // form of the third spectral integral with the twisted seam included.
  function thirdSpectralIntegral(curvatures, sign) {
    const z = curvatures.map((x) => x / 2);
    const next = twistedShift(z, 1, sign), second = twistedShift(z, 2, sign);
    return z.reduce((sum, x, i) =>
      sum + (x * next[i]) ** 2 + 2 * x * (1 + next[i] ** 2) * second[i], 0);
  }

  function objectiveValue(objective, curvatures, torsion, sign) {
    switch (objective) {
      case "design-e1":
      case "e1": return firstHamiltonian(curvatures);
      case "e2": return secondHamiltonian(curvatures, sign);
      case "torsion": return torsion;
      default: throw new RangeError(`Unknown optimization objective: ${objective}`);
    }
  }

  // Gradients in turning-angle coordinates, with an additional common angle
  // mu on the variable-torsion design space. d(kappa_i)/d(phi_i) = D_i.
  function objectiveGradient(objective, curvatures, sign) {
    if (objective === "torsion") return [...curvatures.map(() => 0), 1];
    if (objective === "e1" || objective === "design-e1") {
      const gradient = curvatures.map((kappa) => kappa / 2);
      if (objective === "design-e1") gradient.push(0);
      return gradient;
    }
    const prev = twistedShift(curvatures, -1, sign);
    const next = twistedShift(curvatures, 1, sign);
    return curvatureWeights(curvatures).map((weight, i) => weight * (prev[i] + next[i]) / 2);
  }

  /**
   * Distance from the torsion-critical locus. Critical configurations solve
   * D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n] with
   * lambda = 2 cos(mu) + E2 / N (the stationary recurrence). The residual is
   * relative to |kappa|; `qrt` holds the biquadratic invariant
   * J[n] = D[n-1] D[n] - (lambda / 4) kappa[n-1] kappa[n], constant along a
   * critical sequence.
   */
  function recurrenceDiagnostics(curvatures, torsionAngle, sign) {
    const n = curvatures.length;
    const weights = curvatureWeights(curvatures);
    const previous = twistedShift(curvatures, -1, sign);
    const next = twistedShift(curvatures, 1, sign);
    const multiplier =
      2 * Math.cos(torsionAngle) + secondHamiltonian(curvatures, sign) / n;
    const scale = vectorNorm(curvatures);
    const residual = weights.map(
      (weight, index) =>
        weight * (previous[index] + next[index]) - multiplier * curvatures[index],
    );
    const previousWeights = twistedShift(weights, -1, 1);
    const qrt = weights.map(
      (weight, index) =>
        previousWeights[index] * weight -
        0.25 * multiplier * previous[index] * curvatures[index],
    );
    return {
      multiplier,
      residual: scale < 1e-12 ? NaN : vectorNorm(residual) / scale,
      qrt,
    };
  }

  /**
   * Rotation (row-major 3 × 3) minimising sum |R p[i] − q[i]|² for centred
   * point sets, by Horn's quaternion method.
   */
  function bestRotation(points, reference) {
    const s = new Array(9).fill(0);
    points.forEach((p, index) => {
      const q = reference[index];
      for (let row = 0; row < 3; row += 1) {
        for (let col = 0; col < 3; col += 1) s[3 * row + col] += p[row] * q[col];
      }
    });
    const [sxx, sxy, sxz, syx, syy, syz, szx, szy, szz] = s;
    const matrix = [
      [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
      [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
      [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
      [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    const vectors = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
    const scale = matrix.flat().reduce((sum, value) => sum + value * value, 0);
    for (let sweep = 0; sweep < 40; sweep += 1) {
      let off = 0;
      for (let p = 0; p < 4; p += 1) {
        for (let q = p + 1; q < 4; q += 1) off += matrix[p][q] ** 2;
      }
      if (off <= 1e-28 * scale) break;
      for (let p = 0; p < 4; p += 1) {
        for (let q = p + 1; q < 4; q += 1) {
          if (Math.abs(matrix[p][q]) < 1e-300) continue;
          const theta = (matrix[q][q] - matrix[p][p]) / (2 * matrix[p][q]);
          const t = Math.sign(theta || 1) /
            (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const c = 1 / Math.sqrt(t * t + 1);
          const sn = t * c;
          for (let k = 0; k < 4; k += 1) {
            const kp = matrix[k][p];
            const kq = matrix[k][q];
            matrix[k][p] = c * kp - sn * kq;
            matrix[k][q] = sn * kp + c * kq;
          }
          for (let k = 0; k < 4; k += 1) {
            const pk = matrix[p][k];
            const qk = matrix[q][k];
            matrix[p][k] = c * pk - sn * qk;
            matrix[q][k] = sn * pk + c * qk;
          }
          for (let k = 0; k < 4; k += 1) {
            const vp = vectors[k][p];
            const vq = vectors[k][q];
            vectors[k][p] = c * vp - sn * vq;
            vectors[k][q] = sn * vp + c * vq;
          }
        }
      }
    }
    let best = 0;
    for (let index = 1; index < 4; index += 1) {
      if (matrix[index][index] > matrix[best][best]) best = index;
    }
    const [w, x, y, z] = vectors.map((row) => row[best]);
    return [
      w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
    ];
  }

  const frameFromColumns = (tangent, normal, binormal) => [
    tangent[0], normal[0], binormal[0],
    tangent[1], normal[1], binormal[1],
    tangent[2], normal[2], binormal[2],
  ];

  function reconstruct(curvatures, torsionAngle, sign, initialFrame) {
    const frames = [initialFrame.slice()];
    const vertices = [[0, 0, 0]];
    const shiftedAngles = twistedShift(curvatureAngles(curvatures), 1, sign);
    const torsionRotation = rotation1(torsionAngle);
    for (let index = 0; index < curvatures.length; index += 1) {
      vertices.push(add(vertices[index], matrixColumn(frames[index], 0)));
      frames.push(matrixMultiply(
        frames[index],
        matrixMultiply(torsionRotation, rotation3(shiftedAngles[index])),
      ));
    }
    return { frames, vertices };
  }

  function closureData(configuration, sign) {
    const target = configuration.frames[0].map((x, i) => (i % 3 === 0 ? x : sign * x));
    const targetTranspose = transpose(target);
    const relative = matrixMultiply(targetTranspose, configuration.frames.at(-1));
    const residual = [
      ...configuration.vertices.at(-1),
      0.5 * (relative[7] - relative[5]),
      0.5 * (relative[2] - relative[6]),
      0.5 * (relative[3] - relative[1]),
    ];
    // The skew rotation residual also vanishes at a half turn. Keep the
    // branch containing the target frame for the optimizer's feasibility check.
    const nearTarget = relative[0] + relative[4] + relative[8] > 1;
    return { targetTranspose, relative, residual, nearTarget };
  }

  function angleClosureJacobian(configuration, closure, sign, varyTorsion) {
    const { frames, vertices } = configuration;
    const n = vertices.length - 1;
    const end = vertices[n];
    const q = closure.relative;
    const trace = q[0] + q[4] + q[8];
    function column(translation, axis) {
      const a = matrixVector3(closure.targetTranspose, axis);
      const qa = matrixVector3(q, a);
      return [...translation, ...a.map((v, j) => (trace * v - qa[j]) / 2)];
    }
    // Varying phi_i rotates the rest of the chain about hinge i. The
    // coordinate phi_0 enters the terminal transition as phi_N = sign*phi_0.
    const columns = new Array(n);
    for (let i = 1; i <= n; i += 1) {
      const axis = scale(matrixColumn(frames[i], 2), i === n ? sign : 1);
      columns[i % n] = column(cross(axis, subtract(end, vertices[i])), axis);
    }
    if (varyTorsion) {
      let translation = [0, 0, 0], axis = [0, 0, 0];
      for (let i = 0; i < n; i += 1) {
        const tangent = matrixColumn(frames[i], 0);
        axis = add(axis, tangent);
        translation = add(translation, cross(tangent, subtract(end, vertices[i])));
      }
      columns.push(column(translation, axis));
    }
    return transposeRectangular(columns);
  }

  /**
   * The Jacobian of the 2N + 3 constraints |B[n]|² = 1, <B[n], B[n+1]> = c
   * and Σ B[n] × B[n+1] = 0, where B[N] = σ B[0], with respect to the free
   * binormals B[0], …, B[N−1] (3N columns) and, if `free`, the torsion
   * cosine c (one more column).
   */
  function constraintJacobian(binormals, sign, free = false) {
    const n = binormals.length;
    const rows = Array.from({ length: 2 * n + 3 }, () => new Float64Array(3 * n + (free ? 1 : 0)));
    for (let i = 0; i < n; i += 1) {
      const j = (i + 1) % n, seam = j === 0 ? sign : 1;
      const b = binormals[i], next = scale(binormals[j], seam);
      if (free) rows[n + i][3 * n] = -1;
      for (let axis = 0; axis < 3; axis += 1) {
        rows[i][3 * i + axis] = 2 * b[axis];
        rows[n + i][3 * i + axis] = next[axis];
        rows[n + i][3 * j + axis] = seam * b[axis];
        // (u × v)[axis] = u[p] v[q] − u[q] v[p] for the cyclic (axis, p, q).
        const p = (axis + 1) % 3, q = (axis + 2) % 3, row = rows[2 * n + axis];
        row[3 * i + p] += next[q];
        row[3 * i + q] -= next[p];
        row[3 * j + q] += seam * b[p];
        row[3 * j + p] -= seam * b[q];
      }
    }
    return rows;
  }

  function centredVertices(configuration) {
    const period = configuration.vertices.length - 1;
    const centre = configuration.vertices.slice(0, period).reduce(add, [0, 0, 0]);
    const mean = scale(centre, 1 / period);
    return configuration.vertices.map((vertex) => subtract(vertex, mean));
  }

  /** Helicoid between two oriented hinge axes perpendicular to a straight link. */
  function ribbonPlateMesh(start, end, startHinge, endHinge, halfWidth) {
    const edge = subtract(end, start);
    const length = norm(edge);
    const tangent = normalise(edge);
    const first = normalise(startHinge);
    const last = normalise(endHinge);
    const transverse = cross(tangent, first);
    const twist = Math.atan2(dot(transverse, last), dot(first, last));
    const lengthSegments = 16;
    const widthSegments = 4;
    const stride = widthSegments + 1;
    const positions = [], normals = [], fractions = [], indices = [], boundary = [];
    for (let row = 0; row <= lengthSegments; row += 1) {
      const t = row / lengthSegments;
      const centre = row === lengthSegments ? end : add(start, scale(edge, t));
      const director = row === lengthSegments ? last : add(
        scale(first, Math.cos(t * twist)), scale(transverse, Math.sin(t * twist)),
      );
      const normalAtCentre = cross(tangent, director);
      for (let column = 0; column <= widthSegments; column += 1) {
        const offset = halfWidth * (2 * column / widthSegments - 1);
        positions.push(...add(centre, scale(director, offset)));
        // Cross product of the derivatives of centre(t) + offset * director(t).
        normals.push(...normalise(subtract(
          scale(normalAtCentre, length), scale(tangent, offset * twist),
        )));
        fractions.push(t);
        if (row < lengthSegments && column < widthSegments) {
          const a = row * stride + column;
          const b = a + stride;
          indices.push(a, b, a + 1, b, b + 1, a + 1);
        }
      }
      if (row < lengthSegments) {
        const left = row * stride;
        const right = left + widthSegments;
        boundary.push(left, left + stride, right, right + stride);
      }
    }
    return { positions, normals, fractions, indices, boundary };
  }

  function inferCycle(data) {
    if (!data || !Array.isArray(data.hinges) || data.hinges.length < 4) {
      throw new Error("The JSON file must contain a ‘hinges’ array.");
    }
    const statedN = Number(data.n ?? data.metadata?.n);
    const n = Number.isInteger(statedN) ? statedN : data.hinges.length - 1;
    if (n < 3) throw new Error("A ring needs at least three hinges.");
    if (data.hinges.length < n + 1) {
      throw new Error("The hinges array must include its terminal value.");
    }
    for (const hinge of data.hinges.slice(0, n + 1)) {
      if (!Array.isArray(hinge) || hinge.length !== 3 || !hinge.every(Number.isFinite)) {
        throw new Error("Each hinge must be an array of three finite numbers.");
      }
    }
    const binormals = data.hinges.slice(0, n + 1).map(normalise);
    const same = norm(subtract(binormals[n], binormals[0]));
    const opposite = norm(add(binormals[n], binormals[0]));
    const sign = same <= opposite ? 1 : -1;
    if (Math.min(same, opposite) > 2e-4) {
      throw new Error("The terminal hinge does not close with either orientation.");
    }
    const cosines = [];
    const tangents = [];
    for (let index = 0; index < n; index += 1) {
      cosines.push(dot(binormals[index], binormals[index + 1]));
      tangents.push(normalise(cross(binormals[index], binormals[index + 1])));
    }
    const cosineMean = cosines.reduce((sum, value) => sum + value, 0) / n;
    const cosineSpread = Math.sqrt(
      cosines.reduce((sum, value) => sum + (value - cosineMean) ** 2, 0) / n,
    );
    if (cosineSpread > 2e-4) {
      throw new Error(
        `Adjacent hinges do not have constant torsion (σ = ${cosineSpread.toExponential(2)}).`,
      );
    }
    if (Math.abs(cosineMean) > 1 - 1e-10) {
      throw new Error("The torsion angle must lie strictly between 0 and π.");
    }
    const torsionAngle = Math.acos(Math.max(-1, Math.min(1, cosineMean)));
    const normals = binormals.slice(0, n).map((binormal, index) =>
      cross(binormal, tangents[index]),
    );
    const curvatures = tangents.map((tangent, index) => {
      const previous = tangents[(index - 1 + n) % n];
      const sine = dot(tangent, cross(binormals[index], previous));
      const cosine = dot(previous, tangent);
      return 2 * Math.tan(Math.atan2(sine, cosine) / 2);
    });
    return {
      name: data.name,
      n,
      sign,
      torsionAngle,
      curvatures,
      initialFrame: frameFromColumns(tangents[0], normals[0], binormals[0]),
      metadata: { ...(data.metadata || {}) },
    };
  }

  // Torsion continuation and optimisation stay this far from 0 and pi, where
  // the ring degenerates to a planar polygon.
  const TORSION_MARGIN = 0.08;

  class Model {
    constructor(data) {
      const parsed = inferCycle(data);
      if (data.comment !== undefined && typeof data.comment !== "string") {
        throw new Error("The JSON comment must be a string.");
      }
      this.comment = data.comment ?? "";
      Object.assign(this, parsed);
      this.name = String(parsed.name || parsed.metadata.name || `k${parsed.n}`);
      this.configuration = reconstruct(
        this.curvatures,
        this.torsionAngle,
        this.sign,
        this.initialFrame,
      );
      this.initialState = this.snapshot();
      this.flowTime = 0;
      this.flowTimes = {};
    }

    snapshot() {
      return {
        curvatures: this.curvatures.slice(),
        torsionAngle: this.torsionAngle,
        initialFrame: this.initialFrame.slice(),
      };
    }

    restore(state = this.initialState) {
      this.curvatures = state.curvatures.slice();
      this.torsionAngle = state.torsionAngle;
      this.initialFrame = state.initialFrame.slice();
      this.flowTime = 0;
      this.flowTimes = {};
      this.update();
    }

    /**
     * Add to the record of the flows run from the initial configuration,
     * keyed by j. The flows commute, so the total time of each X(j)
     * describes the state that was reached.
     */
    recordFlow(flow, time) {
      this.flowTimes[flow] = (this.flowTimes[flow] ?? 0) + time;
    }

    /** Replace the state by closed binormals with the same N and monodromy. */
    setBinormals(binormals) {
      const parsed = inferCycle({ n: this.n, hinges: binormals });
      if (parsed.sign !== this.sign) {
        throw new Error("The new binormals have a different monodromy.");
      }
      this.curvatures = parsed.curvatures;
      this.torsionAngle = parsed.torsionAngle;
      this.initialFrame = parsed.initialFrame;
      this.update();
    }

    /** The binormals B[0], …, B[N], with B[N] = σ B[0]. */
    get binormals() {
      return this.configuration.frames.map((frame) => matrixColumn(frame, 2));
    }

    update() {
      this.configuration = reconstruct(
        this.curvatures,
        this.torsionAngle,
        this.sign,
        this.initialFrame,
      );
    }

    displayVertices(curvatures = this.curvatures, torsion = this.torsionAngle) {
      return centredVertices(
        reconstruct(curvatures, torsion, this.sign, this.initialFrame),
      );
    }

    residual(curvatures = this.curvatures, torsion = this.torsionAngle) {
      const configuration = reconstruct(
        curvatures,
        torsion,
        this.sign,
        this.initialFrame,
      );
      return closureData(configuration, this.sign).residual;
    }

    /** The 6 × N Jacobian of the closure residual with respect to the curvatures. */
    closureJacobian(curvatures = this.curvatures, torsion = this.torsionAngle) {
      const configuration = reconstruct(curvatures, torsion, this.sign, this.initialFrame);
      const closure = closureData(configuration, this.sign);
      // dφ/dκ = 1 / (1 + κ²/4).
      const weights = curvatureWeights(curvatures);
      return angleClosureJacobian(configuration, closure, this.sign, false)
        .map((row) => row.map((value, i) => value / weights[i]));
    }

    /**
     * The 3 × N Jacobian of the centred vertex `index` with respect to the
     * curvatures. Bending at hinge i ≥ 1 turns vertices i + 1, …, N about
     * B[i] through vertex i; φ[0] moves no vertex.
     */
    vertexJacobian(index, curvatures = this.curvatures) {
      const { frames, vertices } = reconstruct(
        curvatures, this.torsionAngle, this.sign, this.initialFrame);
      const n = this.n, weights = curvatureWeights(curvatures);
      const rows = [0, 1, 2].map(() => new Array(n).fill(0));
      for (let i = 1; i < n; i += 1) {
        const axis = matrixColumn(frames[i], 2);
        const turned = (k) => (k > i ? cross(axis, subtract(vertices[k], vertices[i])) : [0, 0, 0]);
        let mean = [0, 0, 0];
        for (let k = i + 1; k < n; k += 1) mean = add(mean, turned(k));
        const column = subtract(turned(index), scale(mean, 1 / n));
        for (let row = 0; row < 3; row += 1) rows[row][i] = column[row] / weights[i];
      }
      return rows;
    }

    project(maxIterations = 8, tolerance = 2e-8) {
      for (let iteration = 0; iteration < maxIterations; iteration += 1) {
        const residual = this.residual();
        if (vectorNorm(residual) < tolerance) {
          this.update();
          return true;
        }
        const correction = clampVector(
          leastNormCorrection(this.closureJacobian(), residual, 1e-10),
          0.35,
        );
        this.curvatures = this.curvatures.map(
          (value, index) => value + correction[index],
        );
      }
      this.update();
      return vectorNorm(this.residual()) < Math.min(2e-5, 100 * tolerance);
    }

    setTorsion(target) {
      const next = Math.max(
        TORSION_MARGIN, Math.min(Math.PI - TORSION_MARGIN, Number(target)));
      const previous = this.snapshot();
      const steps = Math.max(
        1,
        Math.ceil(Math.abs(next - this.torsionAngle) / 0.025),
      );
      for (let step = 1; step <= steps; step += 1) {
        this.torsionAngle = previous.torsionAngle +
          ((next - previous.torsionAngle) * step) / steps;
        if (!this.project(12, 1e-8)) {
          this.curvatures = previous.curvatures;
          this.torsionAngle = previous.torsionAngle;
          this.update();
          return false;
        }
      }
      return true;
    }

    dragVertex(vertexIndex, target) {
      const index = Math.max(0, Math.min(this.n - 1, vertexIndex));
      for (let iteration = 0; iteration < 7; iteration += 1) {
        const residual = this.residual();
        const constraintJacobian = this.closureJacobian();
        const constraintTranspose = transposeRectangular(constraintJacobian);
        const constraintGram = addDiagonal(
          multiplyRectangular(constraintJacobian, constraintTranspose),
          1e-9,
        );
        const identity = Array.from({ length: this.n }, (_, row) =>
          Array.from({ length: this.n }, (_, column) => (row === column ? 1 : 0)),
        );
        const inverseColumns = [];
        for (let column = 0; column < 6; column += 1) {
          const basis = new Array(6).fill(0);
          basis[column] = 1;
          inverseColumns.push(solveLinear(constraintGram, basis));
        }
        if (inverseColumns.some((column) => column === null)) return false;
        const inverseGram = transposeRectangular(inverseColumns);
        const projectorCorrection = multiplyRectangular(
          multiplyRectangular(constraintTranspose, inverseGram),
          constraintJacobian,
        );
        const projector = identity.map((row, rowIndex) =>
          row.map((value, columnIndex) =>
            value - projectorCorrection[rowIndex][columnIndex],
          ),
        );
        const constraintStep = leastNormCorrection(
          constraintJacobian,
          residual,
          1e-9,
        );
        const positionJacobian = this.vertexJacobian(index);
        const position = this.displayVertices()[index];
        const wanted = subtract(target, position);
        const alreadyMoved = matrixVector(positionJacobian, constraintStep);
        const tangentJacobian = multiplyRectangular(positionJacobian, projector);
        const dragGram = addDiagonal(
          multiplyRectangular(
            tangentJacobian,
            transposeRectangular(positionJacobian),
          ),
          3e-4,
        );
        const dragMultiplier = solveLinear(
          dragGram,
          subtract(wanted, alreadyMoved),
        );
        if (dragMultiplier === null) return false;
        const tangentStep = matrixVector(
          multiplyRectangular(projector, transposeRectangular(positionJacobian)),
          dragMultiplier,
        );
        const totalStep = clampVector(
          constraintStep.map(
            (value, site) => value + 0.72 * tangentStep[site],
          ),
          0.28,
        );
        this.curvatures = this.curvatures.map(
          (value, site) => value + totalStep[site],
        );
      }
      // At a torsion extremum the closure Jacobian drops rank and Newton's
      // restoration converges only linearly, so a few iterations do not close
      // the ring: the caller finishes with project(96) when the drag ends.
      // Elsewhere this stops after two or three iterations.
      return this.project(24, 2e-8);
    }

    optimizationValue(objective) {
      return objectiveValue(objective, this.curvatures, this.torsionAngle, this.sign);
    }

    /** Take one monotone projected-gradient step on the closed configuration space. */
    optimizeStep(objective, direction) {
      if (direction !== "min" && direction !== "max") {
        throw new RangeError("Optimization direction must be min or max.");
      }
      // A sample stored with rounded hinges is open by slightly more than the
      // feasibility tolerance below: close it before the first step. A ring
      // that is open by more is left as it is and reported as stalled.
      const defect = vectorNorm(this.residual());
      if (defect >= 2e-10 && defect < 1e-5) {
        const open = this.curvatures;
        if (!this.project(60, 1e-12)) {
          this.curvatures = open;
          this.update();
        }
      }
      const value = this.optimizationValue(objective);
      const varyTorsion = objective === "torsion" || objective === "design-e1";
      const base = curvatureAngles(this.curvatures);
      if (varyTorsion) base.push(this.torsionAngle);
      const closure = closureData(this.configuration, this.sign);
      const jacobian = angleClosureJacobian(this.configuration, closure, this.sign, varyTorsion);
      const gradient = objectiveGradient(objective, this.curvatures, this.sign);
      const normalCorrection = leastNormCorrection(jacobian, matrixVector(jacobian, gradient));
      const ascent = gradient.map((v, i) => v + normalCorrection[i]);
      const slope = vectorNorm(ascent);
      const tolerance = 2e-10;
      // For a design energy step the predicted gain is at most slope².
      // Distinguish sub-tolerance improvements from failures of restoration.
      if (objective === "design-e1" && slope ** 2 <= 1e-12 * (1 + Math.abs(value)) &&
          closure.nearTarget && vectorNorm(closure.residual) < tolerance) {
        return { status: "converged", value };
      }
      if (slope <= 1e-8 * Math.max(1, vectorNorm(gradient))) {
        const feasible = closure.nearTarget && vectorNorm(closure.residual) < tolerance;
        const status = feasible ? "stationary" : "stalled";
        return { status, value };
      }

      const sense = direction === "min" ? -1 : 1;
      const unit = ascent.map((v) => sense * v / slope);
      const accept = (curvatures, torsion, configuration, minimumGain) => {
        const next = objectiveValue(objective, curvatures, torsion, this.sign);
        if (!Number.isFinite(next) ||
            sense * (next - value) <= Math.max(1e-12 * (1 + Math.abs(value)), minimumGain)) {
          return null;
        }
        this.curvatures = curvatures;
        this.torsionAngle = torsion;
        this.configuration = configuration;
        return { status: "advanced", value: next };
      };
      // The trust radius is an angle-coordinate distance in radians. Every
      // trial, including the Newton restoration, stays local to the same chart.
      let distance = Math.min(0.18, slope);
      for (let attempt = 0; attempt < 15; attempt += 1, distance /= 2) {
        let candidate = base.map((v, i) => v + distance * unit[i]);
        let restoration = 0;
        for (let iteration = 0; iteration < 10; iteration += 1) {
          const torsion = varyTorsion ? candidate[this.n] : this.torsionAngle;
          const angles = varyTorsion ? candidate.slice(0, this.n) : candidate;
          if (!(torsion >= TORSION_MARGIN && torsion <= Math.PI - TORSION_MARGIN) ||
              !angles.every((phi) => Math.abs(phi) < Math.PI)) break;
          const curvatures = angles.map((phi) => 2 * Math.tan(phi / 2));
          const configuration = reconstruct(curvatures, torsion, this.sign, this.initialFrame);
          const trial = closureData(configuration, this.sign);
          if (!trial.nearTarget) break;
          // At a singular fibre a spurious linearized direction can have a
          // quadratic closure defect. Shrinking that trial alone must not
          // pass the feasibility test without actually reducing the defect.
          const feasibilityTolerance = Math.min(tolerance, 1e-4 * distance ** 2);
          if (vectorNorm(trial.residual) < feasibilityTolerance) {
            const result = accept(curvatures, torsion, configuration, 1e-4 * distance * slope);
            if (result) return result;
            break;
          }
          const rows = angleClosureJacobian(configuration, trial, this.sign, varyTorsion);
          const correction = leastNormCorrection(rows, trial.residual);
          restoration += vectorNorm(correction);
          if (!(restoration < distance / 2)) break;
          candidate = candidate.map((v, i) => v + correction[i]);
        }
      }
      // The acceptance threshold stops a run at a relative slope of about
      // 1e-6, well below that of a run blocked by a fold or a singular fibre.
      const settled = closure.nearTarget && vectorNorm(closure.residual) < tolerance &&
        slope <= 2e-5 * Math.max(1, vectorNorm(gradient));
      const atLimit = varyTorsion && Math.min(this.torsionAngle, Math.PI - this.torsionAngle) <
        TORSION_MARGIN + 1e-4;
      return { status: settled ? "converged" : atLimit ? "limit" : "stalled", value };
    }

    vectorField(flow, values = this.curvatures) {
      return flowField(values, this.torsionAngle, flow, this.sign);
    }

    advanceFlow(flow, requestedStep) {
      const start = this.curvatures;
      const field = (values) => this.vectorField(flow, values);
      const first = field(start);
      if (requestedStep === 0) return 0;
      const speed = reach(first, start);
      if (!Number.isFinite(speed) || !Number.isFinite(requestedStep)) {
        throw new RangeError("The flow requires a finite velocity and time step.");
      }
      const step = Math.sign(requestedStep) * Math.min(
        Math.abs(requestedStep), speed === 0 ? Infinity : displacementLimit / speed,
      );
      let accepted;
      // The stage test of the plain step suits X(1) and X(2). It does not see
      // the rounding noise of the other fields, which grows like 2^|j|: those
      // always go through the step-doubling check.
      if (flow === 1 || flow === 2) {
        const substeps = Math.abs(step) * speed > displacementLimit / 2 ? 2 : 1;
        let trial = { next: start };
        for (let part = 0; part < substeps && trial.next; part += 1) {
          const slope = part === 0 ? first : field(trial.next);
          trial = rk4Trial(trial.next, field, step / substeps, slope, true);
        }
        if (trial.next) accepted = { next: trial.next, step };
      }
      accepted ??= adaptiveFlowStep(start, field, step, first);
      const nextTime = this.flowTime + accepted.step;
      if (!Number.isFinite(nextTime)) throw new RangeError("The flow time overflowed.");
      this.curvatures = accepted.next;
      this.flowTime = nextTime;
      this.recordFlow(flow, accepted.step);
      this.update();
      return accepted.step;
    }

    /**
     * Run X(1) and X(j) for equal times in both orders, starting at this
     * exact pose, and compare the end points.
     */
    compareFlowComposition(flow) {
      const flows = [1, flow];
      const fields = flows.map((j) => this.vectorField(j));
      const speeds = fields.map(vectorNorm);
      const times = speeds.map((speed) => Math.min(0.025, 0.04 / Math.max(speed, EPSILON)));
      const start = this.snapshot();
      const probe = new Model(this.toJSON());
      function compose(sequence) {
        probe.restore(start);
        for (const i of sequence) {
          let elapsed = 0;
          for (let step = 0; step < 100 && elapsed < times[i]; step++) {
            elapsed += probe.advanceFlow(flows[i], Math.min(times[i] / 8, times[i] - elapsed));
          }
          if (times[i] - elapsed > 1e-12 * times[i]) {
            throw new RangeError("These flows need smaller increments at this configuration.");
          }
        }
        return probe.curvatures.slice();
      }
      const forward = compose([0, 1]);
      const reversed = compose([1, 0]);
      const i3 = (kappa) => thirdSpectralIntegral(kappa, this.sign);
      const initialIntegral = i3(start.curvatures);
      const products = fields[0].reduce((sum, x, i) => sum + x * fields[1][i], 0);
      return {
        times, speeds,
        relativeTransverse: speeds.every((x) => x > 128 * Number.EPSILON * Math.max(1, ...speeds))
          ? vectorNorm(fields[1].map((x, i) => x - products / speeds[0] ** 2 * fields[0][i])) / speeds[1]
          : null,
        endpointError: vectorNorm(forward.map((x, i) => x - reversed[i])),
        initialIntegral, integralDrift: Math.max(
          Math.abs(i3(forward) - initialIntegral), Math.abs(i3(reversed) - initialIntegral)),
        foldMargin: Math.PI - Math.max(...curvatureAngles(start.curvatures).map(Math.abs)),
        energyBound: 2 * Math.asin(Math.exp(-firstHamiltonian(start.curvatures) / 2)),
      };
    }

    diagnostics() {
      const closure = norm(
        this.configuration.vertices[this.configuration.vertices.length - 1],
      );
      const diagonal = [1, 0, 0, 0, this.sign, 0, 0, 0, this.sign];
      const target = matrixMultiply(this.initialFrame, diagonal);
      const finalFrame = this.configuration.frames[this.configuration.frames.length - 1];
      const monodromy = Math.hypot(
        ...finalFrame.map((value, index) => value - target[index]),
      );
      const writhe = gaussWrithe(this.configuration.vertices);
      const twist = this.n * this.torsionAngle / (2 * Math.PI);
      const recurrence = recurrenceDiagnostics(
        this.curvatures,
        this.torsionAngle,
        this.sign,
      );
      return {
        closure,
        monodromy,
        writhe,
        linking: writhe + twist,
        hamiltonian1: firstHamiltonian(this.curvatures),
        hamiltonian2: secondHamiltonian(this.curvatures, this.sign),
        criticality: recurrence.residual,
        multiplier: recurrence.multiplier,
      };
    }

    toJSON() {
      const vertices = centredVertices(this.configuration);
      const tangents = this.configuration.frames
        .slice(0, this.n)
        .map((frame) => matrixColumn(frame, 0));
      return {
        name: this.name,
        comment: this.comment,
        metadata: {
          ...this.metadata,
          name: this.name,
          n: this.n,
          oriented: this.sign === 1,
          edited_in: "Kaleidocycle Studio",
        },
        n: this.n,
        curve: vertices,
        hinges: this.binormals,
        tangents,
        cos_mean: Math.cos(this.torsionAngle),
        cos_std: 0,
      };
    }
  }

  global.Kaleidocycle = Object.freeze({
    Model,
    angleClosureJacobian,
    bestRotation,
    closureData,
    constraintJacobian,
    curvatureAngles,
    firstHamiltonian,
    flowField,
    gaussWrithe,
    inferCycle,
    knotDisplayHalfWidth,
    reconstruct,
    recurrenceDiagnostics,
    ribbonHalfWidths,
    ribbonPlateMesh,
    secondHamiltonian,
    segmentDistance,
    twistedShift,
  });
})(typeof window === "undefined" ? globalThis : window);
