// Bundle adjustment with the Schur complement: Levenberg-Marquardt, fixed intrinsics, first pose held.
import { add, expSO3, inverse3, mul, mulV, skew, solveSpd, type Vec, type Mat3 } from './linalg.ts';
import type { Pose } from './scene.ts';

export interface Obs { view: number; point: number; x: number; y: number }
export interface Problem { f: number; poses: Pose[]; points: Vec[]; obs: Obs[] }

export function residual(f: number, p: Pose, X: Vec, o: Obs): [number, number] {
  const q = add(mulV(p.R, X), p.t);
  return [(f * q[0]) / q[2] - o.x, (f * q[1]) / q[2] - o.y];
}
/** Analytic derivatives: left rotation perturbation, translation, point. */
export function jacobian(f: number, p: Pose, X: Vec): { c: number[][]; x: number[][] } {
  const rx = mulV(p.R, X);
  const q = add(rx, p.t);
  const iz = 1 / q[2];
  const J = [[f * iz, 0, -f * q[0] * iz * iz], [0, f * iz, -f * q[1] * iz * iz]];
  const S = skew(rx);
  const c = J.map((r) => [0, 1, 2].map((k) => -(r[0] * S[k] + r[1] * S[3 + k] + r[2] * S[6 + k])).concat(r));
  const x = J.map((r) => [0, 1, 2].map((k) => r[0] * p.R[k] + r[1] * p.R[3 + k] + r[2] * p.R[6 + k]));
  return { c, x };
}
export function cost(p: Problem): number {
  let s = 0;
  for (const o of p.obs) {
    const P = p.poses[o.view];
    if (P.R[6] * p.points[o.point][0] + P.R[7] * p.points[o.point][1] + P.R[8] * p.points[o.point][2] + P.t[2] <= 1e-6) return Infinity;
    const [a, b] = residual(p.f, P, p.points[o.point], o);
    s += a * a + b * b;
  }
  return s;
}
export interface BaState { problem: Problem; cost: number; lambda: number; done: boolean; history: number[] }
export function startBundle(problem: Problem): BaState {
  const c = cost(problem);
  return { problem, cost: c, lambda: 1e-4, done: false, history: [c] };
}
/** One accepted step, or done when no damping lowers the cost. */
export function stepBundle(s: BaState): void {
  const p = s.problem;
  const n = 6 * (p.poses.length - 1);
  for (let tries = 0; tries < 12; tries++) {
    const S = new Float64Array(n * n);
    const b = new Float64Array(n);
    const V: Mat3[] = p.points.map(() => new Array<number>(9).fill(0));
    const g: Vec[] = p.points.map(() => [0, 0, 0]);
    const W: Map<number, number[]>[] = p.points.map(() => new Map());
    for (const o of p.obs) {
      const P = p.poses[o.view];
      const X = p.points[o.point];
      const r = residual(p.f, P, X, o);
      const J = jacobian(p.f, P, X);
      for (let i = 0; i < 3; i++) {
        g[o.point][i] -= J.x[0][i] * r[0] + J.x[1][i] * r[1];
        for (let j = 0; j < 3; j++) V[o.point][3 * i + j] += J.x[0][i] * J.x[0][j] + J.x[1][i] * J.x[1][j];
      }
      if (o.view === 0) continue;
      const v = 6 * (o.view - 1);
      const w = new Array<number>(18).fill(0);
      for (let i = 0; i < 6; i++) {
        b[v + i] -= J.c[0][i] * r[0] + J.c[1][i] * r[1];
        for (let j = 0; j < 6; j++) S[(v + i) * n + v + j] += J.c[0][i] * J.c[0][j] + J.c[1][i] * J.c[1][j];
        for (let j = 0; j < 3; j++) w[3 * i + j] = J.c[0][i] * J.x[0][j] + J.c[1][i] * J.x[1][j];
      }
      W[o.point].set(v, w);
    }
    for (let i = 0; i < n; i++) S[i * n + i] *= 1 + s.lambda;
    const Vi = V.map((m) => {
      const d = m.slice();
      for (let k = 0; k < 3; k++) d[4 * k] += s.lambda * d[4 * k] + 1e-12;
      return inverse3(d);
    });
    W.forEach((blocks, k) => {
      for (const [va, wa] of blocks) {
        const Y = new Array<number>(18).fill(0);
        for (let i = 0; i < 6; i++) for (let j = 0; j < 3; j++) for (let q = 0; q < 3; q++) Y[3 * i + j] += wa[3 * i + q] * Vi[k][3 * q + j];
        for (let i = 0; i < 6; i++) b[va + i] -= Y[3 * i] * g[k][0] + Y[3 * i + 1] * g[k][1] + Y[3 * i + 2] * g[k][2];
        for (const [vb, wb] of blocks)
          for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) S[(va + i) * n + vb + j] -= Y[3 * i] * wb[3 * j] + Y[3 * i + 1] * wb[3 * j + 1] + Y[3 * i + 2] * wb[3 * j + 2];
      }
    });
    const d = solveSpd(S, b, n);
    if (d) {
      const poses = p.poses.map((P, i) => (i === 0 ? P : { R: mul(expSO3([...d.slice(6 * i - 6, 6 * i - 3)]), P.R), t: add(P.t, [...d.slice(6 * i - 3, 6 * i)]) }));
      const points = p.points.map((X, k) => {
        const h = g[k].slice();
        for (const [v, w] of W[k]) for (let i = 0; i < 6; i++) for (let j = 0; j < 3; j++) h[j] -= w[3 * i + j] * d[v + i];
        return add(X, mulV(Vi[k], h));
      });
      const q: Problem = { f: p.f, poses, points, obs: p.obs };
      const c = cost(q);
      if (c < s.cost) {
        s.done = s.cost - c < 1e-10 * s.cost;
        s.problem = q;
        s.cost = c;
        s.lambda = Math.max(1e-12, s.lambda * 0.15);
        s.history.push(c);
        return;
      }
    }
    s.lambda *= 8;
  }
  s.done = true;
}
