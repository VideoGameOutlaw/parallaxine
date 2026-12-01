// Small dense linear algebra for the page. Matrices are row-major arrays.
export type Vec = number[];
export type Mat3 = number[];

export const dot = (a: Vec, b: Vec): number => a.reduce((s, v, i) => s + v * b[i], 0);
export const norm = (a: Vec): number => Math.sqrt(dot(a, a));
export const scale = (a: Vec, s: number): Vec => a.map((v) => v * s);
export const add = (a: Vec, b: Vec): Vec => a.map((v, i) => v + b[i]);
export const sub = (a: Vec, b: Vec): Vec => a.map((v, i) => v - b[i]);
export const unit = (a: Vec): Vec => scale(a, 1 / norm(a));
export const cross = (a: Vec, b: Vec): Vec => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const mulV = (m: Mat3, v: Vec): Vec => [0, 1, 2].map((i) => m[3 * i] * v[0] + m[3 * i + 1] * v[1] + m[3 * i + 2] * v[2]);
export const transpose = (m: Mat3): Mat3 => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
export const mul = (a: Mat3, b: Mat3): Mat3 => {
  const r = new Array<number>(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) r[3 * i + j] += a[3 * i + k] * b[3 * k + j];
  return r;
};
export const det3 = (m: Mat3): number =>
  m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
export const skew = (v: Vec): Mat3 => [0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0];
export const identity = (): Mat3 => [1, 0, 0, 0, 1, 0, 0, 0, 1];
export function inverse3(m: Mat3): Mat3 {
  const d = 1 / det3(m);
  return [
    (m[4] * m[8] - m[5] * m[7]) * d, (m[2] * m[7] - m[1] * m[8]) * d, (m[1] * m[5] - m[2] * m[4]) * d,
    (m[5] * m[6] - m[3] * m[8]) * d, (m[0] * m[8] - m[2] * m[6]) * d, (m[2] * m[3] - m[0] * m[5]) * d,
    (m[3] * m[7] - m[4] * m[6]) * d, (m[1] * m[6] - m[0] * m[7]) * d, (m[0] * m[4] - m[1] * m[3]) * d,
  ];
}
export function expSO3(w: Vec): Mat3 {
  const q = dot(w, w);
  const th = Math.sqrt(q);
  const a = th < 1e-5 ? 1 - q / 6 : Math.sin(th) / th;
  const b = th < 1e-5 ? 0.5 - q / 24 : (1 - Math.cos(th)) / q;
  const k = skew(w);
  const k2 = mul(k, k);
  return identity().map((v, i) => v + a * k[i] + b * k2[i]);
}

/** Eigen-decomposition of a symmetric n x n matrix by cyclic Jacobi; values ascending, vectors as rows. */
export function symEig(input: number[], n: number): { values: number[]; vectors: number[][] } {
  const a = input.slice();
  const v = new Array<number>(n * n).fill(0);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    let diag = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i === j) diag += a[i * n + j] ** 2; else off += a[i * n + j] ** 2;
    if (off <= 1e-32 * diag) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (a[p * n + q] === 0) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * a[p * n + q]);
        const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const x = a[k * n + p];
          const y = a[k * n + q];
          a[k * n + p] = c * x - s * y;
          a[k * n + q] = s * x + c * y;
        }
        for (let k = 0; k < n; k++) {
          const x = a[p * n + k];
          const y = a[q * n + k];
          a[p * n + k] = c * x - s * y;
          a[q * n + k] = s * x + c * y;
        }
        for (let k = 0; k < n; k++) {
          const x = v[k * n + p];
          const y = v[k * n + q];
          v[k * n + p] = c * x - s * y;
          v[k * n + q] = s * x + c * y;
        }
      }
  }
  const order = [...Array(n).keys()].sort((x, y) => a[x * n + x] - a[y * n + y]);
  return { values: order.map((i) => a[i * n + i]), vectors: order.map((i) => [...Array(n).keys()].map((k) => v[k * n + i])) };
}

/** Solves a symmetric positive definite system; null when the factorisation breaks down. */
export function solveSpd(m: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const l = m.slice();
  for (let j = 0; j < n; j++) {
    for (let i = j; i < n; i++) {
      let s = l[i * n + j];
      for (let k = 0; k < j; k++) s -= l[i * n + k] * l[j * n + k];
      if (i === j) {
        if (!(s > 0)) return null;
        l[j * n + j] = Math.sqrt(s);
      } else l[i * n + j] = s / l[j * n + j];
    }
  }
  const x = b.slice();
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < i; k++) x[i] -= l[i * n + k] * x[k];
    x[i] /= l[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let k = i + 1; k < n; k++) x[i] -= l[k * n + i] * x[k];
    x[i] /= l[i * n + i];
  }
  return x;
}

/** The same generator as the C++ engine: SplitMix64 seeding of xoshiro256**. */
export class Rng {
  private s: bigint[] = [];
  constructor(seed: number) {
    const m = (1n << 64n) - 1n;
    let x = BigInt(seed);
    for (let i = 0; i < 4; i++) {
      x = (x + 0x9e3779b97f4a7c15n) & m;
      let z = x;
      z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & m;
      z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & m;
      this.s.push(z ^ (z >> 31n));
    }
  }
  next(): bigint {
    const m = (1n << 64n) - 1n;
    const rotl = (x: bigint, k: bigint): bigint => ((x << k) | (x >> (64n - k))) & m;
    const s = this.s;
    const r = (rotl((s[1] * 5n) & m, 7n) * 9n) & m;
    const t = (s[1] << 17n) & m;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45n);
    return r;
  }
  uniform(lo = 0, hi = 1): number {
    return lo + (hi - lo) * (Number(this.next() >> 11n) / 2 ** 53);
  }
  below(n: number): number {
    return Number(this.next() % BigInt(n));
  }
  normal(): number {
    const u = 1 - this.uniform();
    const v = this.uniform();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
}
