/* Vectors and number formats shared by the Kaleidocycle Studio scripts. */
(function initialiseFormat(global) {
  "use strict";

  // Vectors of any length, as arrays or typed arrays.
  const dot = (a, b) => {
    let sum = 0;
    for (let i = 0; i < a.length; i += 1) sum += a[i] * b[i];
    return sum;
  };
  const norm = (a) => Math.sqrt(dot(a, a));
  const difference = (a, b) => a.map((value, i) => value - b[i]);
  const scale = (a, factor) => a.map((value) => factor * value);
  const unit = (a) => scale(a, 1 / norm(a));
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
  ];

  // Numbers for display, with the minus sign U+2212.
  const signed = (value) => String(value).replace(/^-/, "−");
  const significant = (value, digits = 8) => Number(value.toPrecision(digits)).toString();
  const metric = (value) => !Number.isFinite(value) ? "—"
    : Math.abs(value) < 1e-3 ? value.toExponential(2) : value.toFixed(6);
  const constantText = (value) => !Number.isFinite(value) ? "—"
    : signed(value !== 0 && (Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3)
      ? value.toExponential(3) : value.toFixed(5));

  global.KaleidocycleFormat = Object.freeze({
    dot, norm, difference, scale, unit, cross, signed, significant, metric, constantText,
  });
})(typeof window === "undefined" ? globalThis : window);
