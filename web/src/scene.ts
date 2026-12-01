// The toy scene and a small ray caster for the prints.
import { add, cross, dot, identity, mul, mulV, norm, scale, sub, transpose, unit, expSO3, type Mat3, type Vec } from './linalg.ts';

export interface Pose { R: Mat3; t: Vec } // camera = R world + t
export interface Cam { f: number; w: number; h: number }
export const centre = (p: Pose): Vec => scale(mulV(transpose(p.R), p.t), -1);
export const toCam = (p: Pose, X: Vec): Vec => add(mulV(p.R, X), p.t);
export function project(c: Cam, p: Pose, X: Vec): [number, number, number] {
  const q = toCam(p, X);
  return [(c.f * q[0]) / q[2] + (c.w - 1) / 2, (c.f * q[1]) / q[2] + (c.h - 1) / 2, q[2]];
}
export function lookAt(eye: Vec, target: Vec): Pose {
  const z = unit(sub(target, eye));
  const x = unit(cross(z, [0, -1, 0]));
  const y = cross(z, x);
  const R = [...x, ...y, ...z];
  return { R, t: scale(mulV(R, eye), -1) };
}
/** Pose of b relative to a, so that x_b = R x_a + t. */
export function relative(a: Pose, b: Pose): Pose {
  const R = mul(b.R, transpose(a.R));
  return { R, t: sub(b.t, mulV(R, a.t)) };
}
export const yaw = (a: number): Mat3 => (a === 0 ? identity() : expSO3([0, a, 0]));

interface Prim { kind: 'quad' | 'sphere'; o: Vec; u: Vec; v: Vec; r: number; tone: number; s: number; seed: number }
const quad = (o: Vec, u: Vec, v: Vec, tone: number, s: number, seed: number): Prim => ({ kind: 'quad', o, u, v, r: 0, tone, s, seed });
function box(lo: Vec, hi: Vec, tone: number, s: number, seed: number): Prim[] {
  const d = sub(hi, lo);
  const x = [d[0], 0, 0];
  const y = [0, d[1], 0];
  const z = [0, 0, d[2]];
  return [quad(lo, x, y, tone, s, seed), quad(lo, y, z, tone, s, seed + 1), quad(lo, z, x, tone, s, seed + 2), quad(hi, scale(x, -1), scale(y, -1), tone, s, seed + 3), quad(hi, scale(y, -1), scale(z, -1), tone, s, seed + 4), quad(hi, scale(z, -1), scale(x, -1), tone, s, seed + 5)];
}
export const boxes: { lo: Vec; hi: Vec }[] = [
  { lo: [-1.7, -0.1, 3.2], hi: [-0.6, 1.2, 4.3] },
  { lo: [0.6, 0.25, 2.7], hi: [1.5, 1.2, 3.5] },
  { lo: [-0.2, -0.95, 4.9], hi: [1.7, 1.2, 5.6] },
];
const prims: Prim[] = [
  quad([-6, 1.2, -2], [12, 0, 0], [0, 0, 11], 0.62, 1.9, 11),
  quad([-6, -4.8, 6.5], [12, 0, 0], [0, 6, 0], 0.78, 1.3, 23),
  ...box(boxes[0].lo, boxes[0].hi, 0.5, 2.6, 31),
  ...box(boxes[1].lo, boxes[1].hi, 0.7, 3.1, 47),
  ...box(boxes[2].lo, boxes[2].hi, 0.42, 2.1, 59),
  { kind: 'sphere', o: [-0.2, 0.65, 3.0], u: [], v: [], r: 0.55, tone: 0.8, s: 2.9, seed: 71 },
];
function hash(x: number, y: number, z: number, s: number): number {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 2147483647) + Math.imul(s, 1274126177)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = Math.imul(h ^ (h >>> 15), 1911520717);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
const fade = (t: number): number => t * t * (3 - 2 * t);
function noise(x: number, y: number, z: number, s: number): number {
  const fx = Math.floor(x);
  const fy = Math.floor(y);
  const fz = Math.floor(z);
  const a = fade(x - fx);
  const b = fade(y - fy);
  const c = fade(z - fz);
  const face = (k: number): number => {
    const p = hash(fx, fy, k, s);
    const q = hash(fx + 1, fy, k, s);
    const r = hash(fx, fy + 1, k, s);
    const t = hash(fx + 1, fy + 1, k, s);
    return (1 - b) * ((1 - a) * p + a * q) + b * ((1 - a) * r + a * t);
  };
  return c === 0 ? face(fz) : (1 - c) * face(fz) + c * face(fz + 1);
}
const light = unit([0.35, -0.8, -0.5]);

// Each quad is stored as origin, normal and the two dual vectors that give its surface coordinates, so the
// inner loop works on plain numbers and allocates nothing.
interface Flat { sphere: boolean; o: Vec; n: Vec; a: Vec; b: Vec; lu: number; lv: number; nn: number; p: Prim }
const flat: Flat[] = prims.map((p) => {
  if (p.kind === 'sphere') return { sphere: true, o: p.o, n: [0, 0, 0], a: [], b: [], lu: 0, lv: 0, nn: 0, p };
  const n = cross(p.u, p.v);
  const q = dot(n, n);
  return { sphere: false, o: p.o, n, a: scale(cross(p.v, n), 1 / q), b: scale(cross(n, p.u), 1 / q), lu: norm(p.u), lv: norm(p.v), nn: Math.sqrt(q), p };
});

/** Nearest hit along a ray: distance in units of d, shade, primitive index. */
export function trace(o: Vec, d: Vec): { s: number; shade: number; id: number } {
  const [ox, oy, oz] = o;
  const [dx, dy, dz] = d;
  let best = Infinity;
  let id = -1;
  let ba = 0;
  let bb = 0;
  for (let i = 0; i < flat.length; i++) {
    const f = flat[i];
    const rx = ox - f.o[0];
    const ry = oy - f.o[1];
    const rz = oz - f.o[2];
    if (f.sphere) {
      const a = dx * dx + dy * dy + dz * dz;
      const b = rx * dx + ry * dy + rz * dz;
      const q = b * b - a * (rx * rx + ry * ry + rz * rz - f.p.r * f.p.r);
      if (q < 0) continue;
      const s = (-b - Math.sqrt(q)) / a;
      if (s <= 1e-6 || s >= best) continue;
      best = s;
      id = i;
      continue;
    }
    const dn = dx * f.n[0] + dy * f.n[1] + dz * f.n[2];
    if (dn === 0) continue;
    const s = -(rx * f.n[0] + ry * f.n[1] + rz * f.n[2]) / dn;
    if (s <= 1e-6 || s >= best) continue;
    const px = rx + s * dx;
    const py = ry + s * dy;
    const pz = rz + s * dz;
    const u = px * f.a[0] + py * f.a[1] + pz * f.a[2];
    if (u < 0 || u > 1) continue;
    const v = px * f.b[0] + py * f.b[1] + pz * f.b[2];
    if (v < 0 || v > 1) continue;
    best = s;
    id = i;
    ba = u;
    bb = v;
  }
  if (id < 0) return { s: Infinity, shade: 0.93, id };
  const f = flat[id];
  let [nx, ny, nz] = f.n;
  let [u, v, w] = [0, 0, 0];
  if (f.sphere) {
    nx = (ox + best * dx - f.o[0]) / f.p.r;
    ny = (oy + best * dy - f.o[1]) / f.p.r;
    nz = (oz + best * dz - f.o[2]) / f.p.r;
    u = nx * f.p.r;
    v = ny * f.p.r;
    w = nz * f.p.r;
  } else {
    const k = (dx * nx + dy * ny + dz * nz > 0 ? -1 : 1) / f.nn;
    nx *= k;
    ny *= k;
    nz *= k;
    u = ba * f.lu;
    v = bb * f.lv;
  }
  let t = 0;
  let amp = 0.5;
  let freq = f.p.s;
  for (let k = 0; k < 3; k++) {
    t += amp * (noise(u * freq, v * freq, w * freq, f.p.seed + 100 * k) - 0.5);
    amp *= 0.6;
    freq *= 2.2;
  }
  const tex = 0.5 + 0.5 * Math.tanh(4 * t);
  return { s: best, shade: f.p.tone * (0.35 + 0.75 * tex) * (0.72 + 0.28 * Math.max(0, nx * light[0] + ny * light[1] + nz * light[2])), id };
}

export interface Print { w: number; h: number; tone: Float32Array; depth: Float32Array }
export function renderPrint(c: Cam, p: Pose, samples = 1): Print {
  const out: Print = { w: c.w, h: c.h, tone: new Float32Array(c.w * c.h), depth: new Float32Array(c.w * c.h) };
  const Rt = transpose(p.R);
  const o = centre(p);
  for (let y = 0; y < c.h; y++)
    for (let x = 0; x < c.w; x++) {
      let s = 0;
      for (let k = 0; k < samples * samples; k++) {
        const sx = x + (Math.floor(k / samples) + 0.5) / samples - 0.5;
        const sy = y + ((k % samples) + 0.5) / samples - 0.5;
        const h = trace(o, mulV(Rt, [(sx - (c.w - 1) / 2) / c.f, (sy - (c.h - 1) / 2) / c.f, 1]));
        s += h.shade;
        if (k === 0) out.depth[y * c.w + x] = Number.isFinite(h.s) ? h.s : 0;
      }
      out.tone[y * c.w + x] = s / (samples * samples);
    }
  return out;
}
