// Two-view geometry: the seven-point and eight-point fundamental matrix, Sampson error and RANSAC.
import { det3, mul, mulV, transpose, symEig, type Mat3, Rng } from './linalg.ts';

export type P2 = [number, number];
export interface Match { a: P2; b: P2 }

function hartley(p: P2[]): { T: Mat3; q: P2[] } {
  const n = p.length;
  const mx = p.reduce((s, v) => s + v[0], 0) / n;
  const my = p.reduce((s, v) => s + v[1], 0) / n;
  const d = p.reduce((s, v) => s + Math.hypot(v[0] - mx, v[1] - my), 0) / n;
  const k = Math.SQRT2 / Math.max(d, 1e-12);
  return { T: [k, 0, -k * mx, 0, k, -k * my, 0, 0, 1], q: p.map((v) => [(v[0] - mx) * k, (v[1] - my) * k]) };
}
/** Null vectors of the epipolar constraint matrix: the eigenvectors of its Gram matrix, smallest first. */
function nullVectors(a: P2[], b: P2[], k: number): number[][] {
  const g = new Array<number>(81).fill(0);
  for (let i = 0; i < a.length; i++) {
    const u = [a[i][0], a[i][1], 1];
    const v = [b[i][0], b[i][1], 1];
    const r = [...Array(9).keys()].map((j) => v[Math.floor(j / 3)] * u[j % 3]);
    for (let x = 0; x < 9; x++) for (let y = 0; y < 9; y++) g[x * 9 + y] += r[x] * r[y];
  }
  return symEig(g, 9).vectors.slice(0, k);
}
const frob = (m: Mat3): Mat3 => {
  const n = Math.sqrt(m.reduce((s, v) => s + v * v, 0));
  return m.map((v) => v / n);
};
function denormalise(F: Mat3, Ta: Mat3, Tb: Mat3): Mat3 {
  return frob(mul(mul(transpose(Tb), F), Ta));
}

/** Real roots of a cubic c0 + c1 t + c2 t^2 + c3 t^3. */
export function cubicRoots(c0: number, c1: number, c2: number, c3: number): number[] {
  const f = (t: number): number => c0 + t * (c1 + t * (c2 + t * c3));
  const s = Math.max(Math.abs(c0), Math.abs(c1), Math.abs(c2), Math.abs(c3));
  if (Math.abs(c3) < 1e-13 * s) {
    if (Math.abs(c2) < 1e-13 * s) return Math.abs(c1) < 1e-300 ? [] : [-c0 / c1];
    const d = c1 * c1 - 4 * c2 * c0;
    return d < 0 ? [] : [(-c1 - Math.sqrt(d)) / (2 * c2), (-c1 + Math.sqrt(d)) / (2 * c2)];
  }
  const bound = 1 + Math.max(Math.abs(c0), Math.abs(c1), Math.abs(c2)) / Math.abs(c3);
  const d = 4 * c2 * c2 - 12 * c3 * c1;
  const cuts = [-bound];
  if (d > 0) cuts.push(...[(-2 * c2 - Math.sqrt(d)) / (6 * c3), (-2 * c2 + Math.sqrt(d)) / (6 * c3)].sort((x, y) => x - y));
  cuts.push(bound);
  const out: number[] = [];
  for (let i = 0; i + 1 < cuts.length; i++) {
    let lo = cuts[i];
    let hi = cuts[i + 1];
    if (f(lo) > 0 === f(hi) > 0) continue;
    const up = f(hi) > 0;
    for (let k = 0; k < 120; k++) {
      const m = (lo + hi) / 2;
      if (f(m) > 0 === up) hi = m; else lo = m;
    }
    out.push((lo + hi) / 2);
  }
  return out;
}

export function fundamental7(m: Match[]): Mat3[] {
  const A = hartley(m.map((x) => x.a));
  const B = hartley(m.map((x) => x.b));
  const [f, g] = nullVectors(A.q, B.q, 2);
  const sum = f.map((v, i) => v + g[i]);
  const dif = f.map((v, i) => g[i] - v);
  const d0 = det3(g);
  const d1 = det3(sum);
  const dm = det3(dif);
  const d3 = det3(f);
  return cubicRoots(d0, 0.5 * (d1 - dm) - d3, 0.5 * (d1 + dm) - d0, d3).map((t) => denormalise(f.map((v, i) => t * v + g[i]), A.T, B.T));
}

export function fundamental8(m: Match[]): Mat3 {
  const A = hartley(m.map((x) => x.a));
  const B = hartley(m.map((x) => x.b));
  const F = nullVectors(A.q, B.q, 1)[0];
  // the nearest rank-two matrix removes the right null direction of the smallest singular value
  const v = symEig(mul(transpose(F), F), 3).vectors[0];
  const Fv = mulV(F, v);
  return denormalise(F.map((x, i) => x - Fv[Math.floor(i / 3)] * v[i % 3]), A.T, B.T);
}

export function sampson(F: Mat3, m: Match): number {
  const l = mulV(F, [m.a[0], m.a[1], 1]);
  const k = mulV(transpose(F), [m.b[0], m.b[1], 1]);
  const e = m.b[0] * l[0] + m.b[1] * l[1] + l[2];
  return Math.abs(e) / Math.sqrt(l[0] * l[0] + l[1] * l[1] + k[0] * k[0] + k[1] * k[1] + 1e-300);
}

export interface RansacState {
  iteration: number;
  needed: number;
  sample: number[];
  best: Mat3 | null;
  bestScore: number;
  inliers: boolean[];
  history: number[]; // best inlier count per iteration
}
/** Draws needed to see one clean sample with the given confidence, sampling without replacement. */
export function trialsNeeded(inliers: number, n: number, m: number, confidence: number): number {
  let p = 1;
  for (let j = 0; j < m; j++) {
    if (inliers - j <= 0) return Infinity;
    p *= (inliers - j) / (n - j);
  }
  return p >= 1 - 1e-12 ? 1 : Math.ceil(Math.log(1 - confidence) / Math.log1p(-p));
}
export function startRansac(n: number): RansacState {
  return { iteration: 0, needed: Infinity, sample: [], best: null, bestScore: Infinity, inliers: new Array<boolean>(n).fill(false), history: [] };
}
/** One seven-point iteration with the truncated quadratic score. Returns the models tried. */
export function stepRansac(s: RansacState, m: Match[], threshold: number, rng: Rng): Mat3[] {
  s.sample = [];
  while (s.sample.length < 7) {
    const k = rng.below(m.length);
    if (!s.sample.includes(k)) s.sample.push(k);
  }
  const models = fundamental7(s.sample.map((i) => m[i]));
  for (const F of models) {
    const e = m.map((x) => sampson(F, x));
    const score = e.reduce((t, v) => t + Math.min(1, (v / threshold) ** 2), 0);
    if (score < s.bestScore) {
      s.bestScore = score;
      s.best = F;
      s.inliers = e.map((v) => v < threshold);
      s.needed = trialsNeeded(s.inliers.filter(Boolean).length, m.length, 7, 0.99);
    }
  }
  s.iteration++;
  s.history.push(s.inliers.filter(Boolean).length);
  return models;
}
